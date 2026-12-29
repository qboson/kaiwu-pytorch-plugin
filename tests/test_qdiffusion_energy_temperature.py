"""Energy reranking must handle zero and invalid energy_temperature values."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class FixedProposal(nn.Module):
    """Minimal proposal stub returning deterministic logits."""

    def __init__(self, vocab_size: int = 8) -> None:
        super().__init__()
        logits = torch.full((vocab_size,), -10.0)
        logits[5] = 10.0
        self.register_buffer("logits", logits)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(*tokens.shape, -1)


class TableEnergy(EnergyModel):
    """Energy oracle that scores each candidate by its token sum."""

    def __init__(self, sign: float = 1.0) -> None:
        super().__init__()
        self.sign = sign

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del noisy_tokens
        return (
            self.sign
            * (candidate_tokens * attention_mask).to(torch.float32).sum(dim=-1, keepdim=True)
        )


def _make_generator(energy_temperature: float, num_candidates: int = 3) -> QDiffusion:
    return QDiffusion(
        proposal_model=FixedProposal(),
        energy_model=TableEnergy(),
        token_spec=SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4),
        config=QDiffusionConfig(
            num_candidates=num_candidates,
            proposal_temperature=0.0,
            proposal_noise_scale=0.0,
            energy_temperature=energy_temperature,
            disable_resample=True,
        ),
    )


@pytest.mark.parametrize("energy_temperature", [0.0, 0])
@pytest.mark.parametrize("api", ["generate", "step"])
def test_zero_energy_temperature_selects_lowest_energy_candidate(
    monkeypatch, energy_temperature, api
):
    """Zero temperature is the deterministic argmin limit of Boltzmann reranking."""
    generator = _make_generator(energy_temperature=energy_temperature, num_candidates=3)
    inputs = torch.tensor(
        [
            [1, 5, 5, 2, 0],
            [1, 5, 5, 2, 0],
        ],
        dtype=torch.long,
    )
    # Row 0 lowest energy at candidate index 1 ([..., 5, 5, ...]);
    # Row 1 lowest energy at candidate index 2 ([..., 5, 6, ...]).
    candidates = torch.tensor(
        [
            [
                [1, 7, 7, 2, 0],
                [1, 5, 5, 2, 0],
                [1, 6, 7, 2, 0],
            ],
            [
                [1, 7, 7, 2, 0],
                [1, 6, 7, 2, 0],
                [1, 5, 6, 2, 0],
            ],
        ],
        dtype=torch.long,
    )
    scores = torch.arange(candidates.numel(), dtype=torch.float32).reshape_as(candidates)
    monkeypatch.setattr(generator, "_sample_candidates", lambda logits, count: (candidates, scores))

    if api == "generate":
        state = generator.generate(inputs, max_steps=1, return_state=True)
    else:
        state = generator.step(generator.initialize_state(inputs, max_steps=1))

    expected_tokens = torch.tensor(
        [
            [1, 5, 5, 2, 0],
            [1, 5, 6, 2, 0],
        ],
        dtype=torch.long,
    )
    torch.testing.assert_close(state["output_tokens"], expected_tokens)
    torch.testing.assert_close(state["output_scores"][0, 1:3], scores[0, 1, 1:3])
    torch.testing.assert_close(state["output_scores"][1, 1:3], scores[1, 2, 1:3])


def test_zero_energy_temperature_breaks_exact_ties_deterministically():
    """Exact minimum-energy ties select the first minimum candidate consistently."""
    generator = _make_generator(energy_temperature=0.0, num_candidates=3)
    noisy = torch.tensor([[1, 3, 3, 2, 0]], dtype=torch.long)
    # Candidates 0 and 2 tie at token sum 1 + 5 + 6 + 2 = 14 (and 1 + 6 + 5 + 2 = 14).
    candidates = torch.tensor(
        [[[1, 5, 6, 2, 0], [1, 7, 7, 2, 0], [1, 6, 5, 2, 0]]],
        dtype=torch.long,
    )
    scores = torch.tensor(
        [[[0.0, -0.1, -0.2, 0.0, 0.0], [0.0, -0.3, -0.4, 0.0, 0.0], [0.0, -0.5, -0.6, 0.0, 0.0]]]
    )

    selected_tokens, selected_scores = generator._select_candidates(noisy, candidates, scores)

    torch.testing.assert_close(selected_tokens, candidates[:, 0])
    torch.testing.assert_close(selected_scores, scores[:, 0])


def test_zero_energy_temperature_with_single_candidate():
    """Single-candidate generation with energy_temperature=0.0 succeeds cleanly."""
    generator = _make_generator(energy_temperature=0.0, num_candidates=1)
    inputs = torch.tensor([[1, 6, 7, 2, 0]], dtype=torch.long)

    generated = generator.generate(inputs, max_steps=1)

    assert generated.shape == inputs.shape
    torch.testing.assert_close(generated, torch.tensor([[1, 5, 5, 2, 0]]))


@pytest.mark.parametrize("bad_temp", [-1.0, -1e-6, float("nan")])
def test_negative_or_nan_energy_temperature_raises_value_error(bad_temp):
    """Negative or NaN energy_temperature must fail loudly with ValueError."""
    generator = _make_generator(energy_temperature=bad_temp, num_candidates=2)
    inputs = torch.tensor([[1, 5, 6, 2, 0]], dtype=torch.long)

    with pytest.raises(ValueError, match="energy_temperature must be non-negative"):
        generator.generate(inputs, max_steps=1)


def test_positive_energy_temperature_preserves_stochastic_reranking():
    """Positive temperatures keep Boltzmann softmax reranking behavior."""
    generator = _make_generator(energy_temperature=1.0, num_candidates=3)
    noisy = torch.tensor([[1, 3, 3, 2, 0]], dtype=torch.long)
    candidates = torch.tensor(
        [[[1, 5, 5, 2, 0], [1, 6, 6, 2, 0], [1, 7, 7, 2, 0]]],
        dtype=torch.long,
    )
    scores = torch.zeros_like(candidates, dtype=torch.float32)

    torch.manual_seed(0)
    selected_tokens, selected_scores = generator._select_candidates(noisy, candidates, scores)

    assert selected_tokens.shape == (1, 5)
    assert selected_scores.shape == (1, 5)
