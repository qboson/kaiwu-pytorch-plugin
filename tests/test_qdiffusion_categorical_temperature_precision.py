"""Temperature scaling must not overflow finite low-precision logits."""

from pathlib import Path
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kaiwu.torch_plugin import EnergyModel, QDiffusion, QDiffusionConfig
from kaiwu.torch_plugin.qdiffusion import SequenceTokenSpec
from kaiwu.torch_plugin._qdiffusion_sampling import sample_from_categorical


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_positive_temperature_promotes_low_precision_before_division(dtype):
    logits = torch.tensor([[40000.0, 40000.0]], dtype=dtype)

    tokens, scores = sample_from_categorical(logits, temperature=0.5)

    expected = torch.distributions.Categorical(
        logits=logits.float() / 0.5
    )
    assert tokens.dtype == torch.int64
    assert tokens.shape == (1,)
    assert scores.dtype == torch.float32
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, expected.log_prob(tokens))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_temperature_scaling_preserves_gradients(dtype):
    logits = torch.tensor([[40000.0, 40000.0]], dtype=dtype, requires_grad=True)

    _tokens, scores = sample_from_categorical(logits, temperature=0.5)
    scores.sum().backward()

    assert scores.dtype == torch.float32
    assert logits.grad is not None
    assert logits.grad.dtype == dtype
    assert torch.isfinite(logits.grad).all()
    tolerance = 2 * torch.finfo(dtype).eps
    torch.testing.assert_close(
        logits.grad.abs(), torch.ones_like(logits), rtol=0, atol=tolerance
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_existing_precision_path_is_unchanged(dtype):
    logits = torch.tensor([[1.0, 2.0, -1.0]], dtype=dtype)
    temperature = 0.7
    torch.manual_seed(123)

    tokens, scores = sample_from_categorical(logits, temperature=temperature)
    torch.manual_seed(123)
    expected_tokens, expected_scores = sample_from_categorical(
        logits, temperature=temperature
    )
    distribution = torch.distributions.Categorical(logits=logits / temperature)

    assert tokens.dtype == torch.int64
    assert scores.dtype == dtype
    torch.testing.assert_close(tokens, expected_tokens)
    torch.testing.assert_close(scores, expected_scores)
    torch.testing.assert_close(scores, distribution.log_prob(tokens))


def test_greedy_low_precision_path_keeps_dtype_and_masking():
    logits = torch.tensor([[-torch.inf, 0.0, -torch.inf]], dtype=torch.float16)

    tokens, scores = sample_from_categorical(logits, temperature=0.0)

    assert tokens.tolist() == [1]
    assert scores.dtype == torch.float16
    assert scores.tolist() == [0.0]


class _HalfProposal(nn.Module):
    """Return finite FP16 logits that overflow when divided by 0.5."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros((), dtype=torch.float16))

    def forward(self, tokens):
        logits = torch.tensor(
            [40000.0, 40000.0, 40000.0, 40000.0, 40000.0, 40000.0],
            dtype=self.anchor.dtype,
            device=tokens.device,
        )
        return logits.view(1, 1, -1).expand(tokens.shape[0], tokens.shape[1], -1)


class _ZeroEnergy(EnergyModel):
    """Minimal EnergyModel implementation with finite scalar scores."""

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        return candidate_tokens.new_zeros(
            (candidate_tokens.shape[0], 1), dtype=torch.float32
        )


def test_public_objective_accepts_finite_half_precision_proposal_logits():
    model = QDiffusion(
        proposal_model=_HalfProposal(),
        energy_model=_ZeroEnergy(),
        token_spec=SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        config=QDiffusionConfig(
            num_diffusion_timesteps=10,
            num_candidates=2,
            proposal_temperature=0.5,
            proposal_noise_scale=0.0,
            disable_resample=True,
        ),
        freeze_proposal=False,
    )

    outputs = model.objective({"targets": torch.tensor([[1, 4, 2]])})

    assert outputs["energy_objective"].shape == (1, 1)
    assert torch.isfinite(outputs["energy_objective"]).all()
