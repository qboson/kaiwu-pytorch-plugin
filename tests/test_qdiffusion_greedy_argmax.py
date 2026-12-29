"""Regression tests for QDiffusion decisions at small logit and score margins."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai._qdiffusion_sampling import (
    sample_from_categorical,
    stochastic_sample_from_categorical,
    stochastic_sample_from_categorical_n,
)
from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


@pytest.mark.parametrize(
    "dtype,margin",
    [
        (torch.bfloat16, 2**-10),
        (torch.float16, 2**-13),
        (torch.float32, 2**-27),
        (torch.float64, 2**-56),
    ],
)
def test_greedy_scores_follow_the_winning_logit(dtype, margin):
    """A strict winner and a true tie require different decisions."""
    logits = torch.tensor(
        [[0.0, margin, -torch.inf], [0.0, 0.0, -torch.inf]],
        dtype=dtype,
        requires_grad=True,
    )
    tokens, scores = sample_from_categorical(logits, temperature=0.0)
    expected = torch.tensor([1, 0])
    torch.testing.assert_close(tokens, expected)
    torch.testing.assert_close(scores, logits.log_softmax(-1)[[0, 1], expected])
    scores.sum().backward()
    gradient = nn.functional.one_hot(expected, num_classes=3) - logits.detach().double().softmax(-1)
    torch.testing.assert_close(logits.grad, gradient.to(dtype))


class PaletteEnergy(EnergyModel):
    """Give two colors opposite slopes and the target zero energy."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        """Return one energy per synthetic image."""
        del noisy_tokens, attention_mask
        slopes = candidate_tokens.eq(5).float() - candidate_tokens.eq(4).float()
        return self.weight * slopes.mean(dim=1)


@pytest.mark.parametrize(
    "dtype,offset,margin",
    [(torch.float32, 0.0, 2**-27), (torch.float64, 16.0, 2**-21), (torch.float64, 2**24, 0.5)],
)
def test_greedy_decode_and_negative_phase_agree_with_raw_logits(dtype, offset, margin):
    """The wrong negative color reverses the energy update at zero weight."""
    row = torch.tensor([0.0] * 5 + [margin, -1.0], dtype=dtype) + offset
    model = QDiffusion(
        nn.Embedding.from_pretrained(row.repeat(7, 1)),
        PaletteEnergy(),
        SequenceTokenSpec(mask_id=0, pad_id=1, bos_id=2, eos_id=3),
        QDiffusionConfig(
            num_diffusion_timesteps=1, proposal_noise_scale=0.0, disable_resample=True
        ),
    )
    targets = torch.full((1, 4), 6)
    outputs = model.objective({"targets": targets})
    outputs["energy_objective"].mean().backward()
    assert model.energy_model.weight.grad.item() == -0.5
    state = model.generate(targets, max_steps=1, return_state=True)
    torch.testing.assert_close(state["output_tokens"], torch.full_like(targets, 5))
    expected = row[4:].double().log_softmax(0)[1].float().expand_as(targets)
    torch.testing.assert_close(state["output_scores"], expected)


@pytest.mark.parametrize("dtype,offset", [(torch.bfloat16, 16.0), (torch.float32, 2.0**20)])
@pytest.mark.parametrize("multiple", [False, True])
def test_gumbel_winner_survives_common_logit_shift(monkeypatch, dtype, offset, multiple):
    """The larger uniform draw wins a tie both before and after a shift."""
    def uniforms(reference):
        return reference.new_tensor([0.5, 0.875, 0.5]).expand_as(reference)

    monkeypatch.setattr(torch, "rand_like", uniforms)
    sampler = (
        stochastic_sample_from_categorical_n if multiple else stochastic_sample_from_categorical
    )
    options = {"n": 3} if multiple else {}
    row = torch.tensor([[0.0, 0.0, -torch.inf]], dtype=dtype)
    tokens, scores = sampler(row, temperature=0.0, noise_scale=0.01, **options)
    shifted, shifted_scores = sampler(row + offset, temperature=0.0, noise_scale=0.01, **options)
    torch.testing.assert_close(tokens, torch.ones_like(tokens))
    torch.testing.assert_close(shifted, tokens)
    torch.testing.assert_close(shifted_scores, scores, rtol=0, atol=0)


def test_shifted_categorical_scores_and_gradients():
    """An equal two-way choice has log probability -log(2) at any offset."""
    logits = torch.tensor([[16.0, 16.0, -torch.inf]], requires_grad=True)
    with torch.random.fork_rng(devices=[]):
        tokens, scores = sample_from_categorical(logits, temperature=1 / 32)
    scores.sum().backward()
    expected = nn.functional.one_hot(tokens, 3).float() - torch.tensor([[0.5, 0.5, 0.0]])
    torch.testing.assert_close(logits.grad, expected * 32)
    torch.testing.assert_close(scores, -torch.tensor([2.0]).log())


class TwoPatches(nn.Module):
    """The second patch has an additional, unlikely color."""

    def forward(self, tokens):
        """Assign exactly half the mass to each legal color at position zero."""
        logits = torch.zeros(*tokens.shape, 7, device=tokens.device)
        logits[:, 0, 4:] = logits.new_tensor([16.0, 16.0, -torch.inf])
        logits[:, 1, 6] = -11 / 32
        return logits


def test_score_rounding_does_not_reverse_the_remasking_order():
    """No color in the second patch can be as likely as one in the first."""
    model = QDiffusion(
        TwoPatches(),
        PaletteEnergy(),
        SequenceTokenSpec(mask_id=0, pad_id=1, bos_id=2, eos_id=3),
        QDiffusionConfig(
            proposal_temperature=1 / 32, proposal_noise_scale=0, disable_resample=True
        ),
    )
    with torch.random.fork_rng(devices=[]):
        state = model.initialize_state(torch.tensor([[4, 5]]), max_steps=2)
        step = model.step(state)
    # The maximum probability at position one is 1 / (2 + exp(-11)).
    torch.testing.assert_close(step["output_masks"], torch.tensor([[False, True]]))
    torch.testing.assert_close(step["output_scores"][0, 0], -torch.tensor(2.0).log())


@pytest.mark.parametrize(
    "dtype,offset,margin,temperature",
    [
        (torch.bfloat16, 26.125, 0.125, 0.1),
        (torch.float16, 26 + 2**-6, 2**-6, 0.0125),
        (torch.float32, 26.0, 2**-19, 1.5e-6),
    ],
)
def test_temperature_preserves_the_gap_between_legal_logits(dtype, offset, margin, temperature):
    """The probability of either draw depends only on the scaled gap."""
    row = torch.tensor([[offset, offset + margin, -torch.inf]], dtype=dtype, requires_grad=True)
    with torch.random.fork_rng(devices=[]):
        tokens, scores = sample_from_categorical(row, temperature)
    scores.sum().backward()
    ref = torch.tensor([0, margin / temperature, -torch.inf], dtype=torch.float64)
    expected = nn.functional.one_hot(tokens, 3) - ref.softmax(-1)
    torch.testing.assert_close(scores, ref.log_softmax(-1)[tokens].to(dtype))
    torch.testing.assert_close(row.grad, (expected / temperature).to(dtype))


def test_decode_preserves_the_scaled_gap_before_narrowing():
    """A gap of two temperatures must not become a fair coin in the FP32 buffer."""
    row = torch.tensor([0.0] * 5 + [2**-21, -torch.inf], dtype=torch.float64) + 16
    model = QDiffusion(
        nn.Embedding.from_pretrained(row.repeat(7, 1)),
        PaletteEnergy(),
        SequenceTokenSpec(mask_id=0, pad_id=1, bos_id=2, eos_id=3),
        QDiffusionConfig(
            proposal_temperature=2**-22, proposal_noise_scale=0, disable_resample=True
        ),
    )
    with torch.random.fork_rng(devices=[]):
        state = model.generate(torch.tensor([[4, 5]]), max_steps=1, return_state=True)
    expected = torch.tensor([0.0, 2.0]).log_softmax(0)
    torch.testing.assert_close(state["output_scores"], expected[state["output_tokens"] - 4])


class NeighborColors(nn.Module):
    """The more certain blue cell is on opposite sides in the two rows."""

    def forward(self, tokens):
        """The other cell turns blue when its neighbor is visible."""
        blue = torch.tensor([[True, False], [False, True]], device=tokens.device)
        weak = torch.where(tokens.flip(1).eq(5), 18.0, -18.0)
        logits = torch.zeros(*tokens.shape, 6, device=tokens.device)
        logits[..., 5] = torch.where(blue, 20.0, weak)
        return logits


def test_high_confidences_remain_ordered_during_decoding():
    """Greedy proposals are correct, but their scores can both round to zero."""
    model = QDiffusion(
        NeighborColors(),
        PaletteEnergy(),
        SequenceTokenSpec(mask_id=0, pad_id=1, bos_id=2, eos_id=3),
        QDiffusionConfig(proposal_noise_scale=0, disable_resample=True),
    )
    with torch.random.fork_rng(devices=[]):
        initial = model.initialize_state(torch.full((2, 2), 4), max_steps=2)
        first = model.step(initial)
        final = model.step(first)
    torch.testing.assert_close(final["output_tokens"], torch.full((2, 2), 5))
    torch.testing.assert_close(first["output_tokens"], torch.tensor([[5, 0], [0, 5]]))


@pytest.mark.parametrize("temperature", [0.0, 0.25, 2.0])
def test_high_confidence_scores_keep_the_winner_gradient(temperature):
    """The most likely token has log probability -log1p(exp(-18))."""
    scale = temperature or 1.0
    logits = torch.tensor([[18 * scale, 0.0, -torch.inf]], requires_grad=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        tokens, scores = sample_from_categorical(logits, temperature)
    scores.sum().backward()
    torch.testing.assert_close(tokens, torch.tensor([0]))
    ratio = torch.tensor([18.0], dtype=torch.float64).neg().exp()
    expected = (ratio / (1 + ratio) / scale).float()
    gradient = torch.stack((expected, -expected, torch.zeros_like(expected)), dim=-1)
    torch.testing.assert_close(scores, -ratio.log1p().float(), atol=0, rtol=1e-6)
    torch.testing.assert_close(logits.grad, gradient, atol=0, rtol=1e-6)


def test_small_half_precision_alternatives_add_up():
    """Each exp(-18) rounds to zero in FP16, but their total is representable."""
    logits = torch.full((1, 1025), -18.0, dtype=torch.float16)
    logits[:, 0] = 0
    logits.requires_grad_()
    tokens, scores = sample_from_categorical(logits, temperature=0.0)
    scores.sum().backward()
    tail = 1024 * torch.tensor([-18.0], dtype=torch.float64).exp()
    torch.testing.assert_close(tokens, torch.tensor([0]))
    torch.testing.assert_close(scores, -tail.log1p().half(), atol=0, rtol=0.005)
    torch.testing.assert_close(logits.grad[:, 0], (tail / (1 + tail)).half(), atol=0, rtol=0.005)
