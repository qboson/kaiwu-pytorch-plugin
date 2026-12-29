"""Positive-tail derivatives in the QDiffusion energy model."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class OppositeLogits(EnergyModel):
    """Two visible bits share one projection gain with opposite signs."""

    def __init__(self):
        super().__init__(
            bm_num_visible=2, bm_num_hidden=1, sampler=SimpleNamespace(solve=self.solve)
        )
        self.gain = nn.Parameter(torch.tensor(17.0 / 32))
        self.calls = 0
        with torch.no_grad():
            self.energy_bm.quadratic_coef.zero_()
            self.energy_bm.linear_bias.copy_(torch.tensor([1.5, 1.0, 0.0]))

    def solve(self, matrix):
        """Return a single inactive hidden bit."""
        self.calls += 1
        assert matrix.shape == (2, 2)
        return np.array([[-1, 1]])

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        """Only the positive token activates the projection."""
        del noisy_tokens, attention_mask
        drive = candidate_tokens.eq(5).float().mean(1) * 32 * self.gain
        return self.score_visible_logits(torch.stack([drive, -drive], dim=1))


def test_fp32_energy_objective_moves_projection_in_the_right_direction():
    """A missing positive-tail derivative reverses the Adam update."""
    row = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    energy = OppositeLogits().cpu()
    model = QDiffusion(
        nn.Embedding.from_pretrained(row.repeat(6, 1)),
        energy,
        SequenceTokenSpec(mask_id=0, pad_id=1, bos_id=2, eos_id=3),
        QDiffusionConfig(num_diffusion_timesteps=1, proposal_noise_scale=0.0),
    )
    optimizer = torch.optim.Adam([energy.gain], lr=0.001)
    losses = model.objective({"targets": torch.full((1, 3), 5)})
    losses["energy_objective"].mean().backward()

    # E+ = -1 - 0.5 * sigmoid(32*gain), E- is independent of gain.
    p = 1 / (1 + math.exp(-17))
    expected = -16 * p * (1 - p) / (1 + math.exp(1 + 0.5 * p))
    assert energy.calls == 2
    assert energy.gain.grad.item() == pytest.approx(expected, rel=2e-6, abs=0)
    optimizer.step()
    assert energy.gain.item() > 17 / 32


@pytest.mark.parametrize("dtype,value", [
    (torch.float16, 9), (torch.bfloat16, 7), (torch.float32, 17), (torch.float64, 38)
])
def test_sigmoid_conditions_keep_values_and_opposite_gradients(dtype, value):
    """The derivative of sigmoid(x) is even, including at saturation."""
    logits = torch.tensor([-value, 0, value], dtype=dtype, requires_grad=True)
    state = EnergyModel().discretize_visible_state(logits)
    torch.testing.assert_close(state, logits.sigmoid(), rtol=0, atol=0)
    (gradient,) = torch.autograd.grad(state.sum(), logits, create_graph=True)
    assert gradient[0].item() == gradient[2].item() > 0.0
    assert gradient[1].item() == 0.25
    (curvature,) = torch.autograd.grad(gradient.sum(), logits)
    assert curvature[0].item() == -curvature[2].item() > 0.0
    assert curvature[1].item() == 0.0


def test_visible_directional_derivative_under_no_grad():
    """Disabling reverse mode must leave forward-mode tangents intact."""
    logits = torch.tensor([-17.0, 17.0])
    with torch.no_grad():
        state, tangent = torch.func.jvp(
            EnergyModel().discretize_visible_state, (logits,), (torch.ones_like(logits),)
        )
    torch.testing.assert_close(state, logits.sigmoid(), rtol=0, atol=0)
    assert tangent[0].item() == tangent[1].item() > 0.0


def test_scaled_half_projection_keeps_the_larger_energy_contribution():
    """Rounding both small probabilities before backward reverses the update."""
    sampler = SimpleNamespace(solve=lambda _: np.array([[-1, 1]]))
    model = EnergyModel(2, 1, sampler).cpu().half().requires_grad_(False)
    with torch.no_grad():
        model.energy_bm.quadratic_coef.zero_()
        model.energy_bm.linear_bias.copy_(torch.tensor([4.0, 1.0, 0.0]))

    gain = nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.Adam([gain], lr=0.01)
    scaler = torch.amp.GradScaler("cpu", init_scale=8192.0)
    logits = torch.stack([16 * gain - 18, -16 * gain - 17]).half()
    energy = model.score_visible_logits(logits.unsqueeze(0))
    loss = nn.functional.softplus(energy).mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    # The inactive hidden bit contributes nothing. The reference differentiates
    # softplus(-4 * sigmoid(16g - 18) - sigmoid(-16g - 17)) before rounding.
    p = 1 / (1 + math.exp(18))
    q = 1 / (1 + math.exp(17))
    expected = 16 * (q * (1 - q) - 4 * p * (1 - p)) / (1 + math.exp(4 * p + q))
    assert gain.grad.item() == pytest.approx(expected, rel=0.01, abs=0)
    scaler.step(optimizer)
    scaler.update()
    assert gain.item() > 0


def test_scaled_half_tangents_survive_a_zero_tail():
    """The probability can round to zero while the directional derivative fits."""
    logits = torch.tensor([-18.0, 18.0], dtype=torch.float16)
    direction = torch.full_like(logits, 8192)
    with torch.no_grad():
        state, tangent = torch.func.jvp(
            EnergyModel().discretize_visible_state, (logits,), (direction,)
        )
    torch.testing.assert_close(state, logits.sigmoid(), rtol=0, atol=0)
    expected = direction.double() * logits.double().sigmoid() * (-logits.double()).sigmoid()
    torch.testing.assert_close(tangent, expected.half(), rtol=0.001, atol=0)
