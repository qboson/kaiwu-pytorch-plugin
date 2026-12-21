"""Regression tests for temperature scaling in noisy QDiffusion sampling."""

import pytest
import torch

from kaiwu.torch_plugin.quantum_ai._qdiffusion_sampling import (
    sample_from_categorical,
    stochastic_sample_from_categorical,
    stochastic_sample_from_categorical_n,
)


def _gumbel_like(tensor: torch.Tensor) -> torch.Tensor:
    """Return the same standard Gumbel noise transform used by the helpers."""
    return -torch.log(-torch.log(torch.rand_like(tensor) + 1e-8) + 1e-8)


@pytest.mark.parametrize(
    ("temperature", "noise_scale"),
    [(0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0)],
)
def test_candidate_sampling_applies_temperature_before_noise(
    temperature, noise_scale
):
    """Positive-temperature candidates follow tempered Gumbel-max sampling."""
    logits = torch.tensor([[[1.0, 0.0]]])
    n = 32

    torch.manual_seed(0)
    tokens, scores = stochastic_sample_from_categorical_n(
        logits, temperature=temperature, noise_scale=noise_scale, n=n
    )

    torch.manual_seed(0)
    expanded = logits.unsqueeze(0).expand(n, *logits.shape)
    expected_logits = expanded / temperature + noise_scale * _gumbel_like(expanded)
    expected_scores, expected_tokens = expected_logits.log_softmax(dim=-1).max(dim=-1)
    assert torch.equal(tokens, expected_tokens)
    torch.testing.assert_close(scores, expected_scores)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_single_sampler_applies_temperature_before_noise(temperature):
    """The single-sequence helper uses the same tempered sampling law."""
    logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    torch.manual_seed(1)
    tokens, scores = stochastic_sample_from_categorical(
        logits, temperature=temperature, noise_scale=1.0
    )

    torch.manual_seed(1)
    expected_logits = logits / temperature + _gumbel_like(logits)
    expected_scores, expected_tokens = expected_logits.log_softmax(dim=-1).max(dim=-1)
    assert torch.equal(tokens, expected_tokens)
    torch.testing.assert_close(scores, expected_scores)


def test_positive_temperature_matches_tempered_softmax_probabilities():
    """Empirical candidate frequencies follow softmax(logits / temperature)."""
    logits = torch.tensor([[[1.0, 0.0]]])
    n = 65536

    for temperature in (0.5, 1.0):
        torch.manual_seed(123)
        tokens, _ = stochastic_sample_from_categorical_n(
            logits, temperature=temperature, noise_scale=1.0, n=n
        )
        measured = (tokens == 1).float().mean().item()
        expected = torch.sigmoid(torch.tensor(-1.0 / temperature)).item()
        assert abs(measured - expected) < 0.01


def test_zero_temperature_keeps_gumbel_max_sampling_unchanged():
    """Temperature 0 remains the untempered Gumbel-max path."""
    logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    torch.manual_seed(2)
    tokens, scores = stochastic_sample_from_categorical_n(
        logits, temperature=0.0, noise_scale=1.0, n=4
    )

    torch.manual_seed(2)
    expanded = logits.unsqueeze(0).expand(4, *logits.shape)
    expected_logits = expanded + _gumbel_like(expanded)
    expected_scores, expected_tokens = expected_logits.log_softmax(dim=-1).max(dim=-1)
    assert torch.equal(tokens, expected_tokens)
    torch.testing.assert_close(scores, expected_scores)


def test_zero_noise_still_uses_categorical_temperature_sampling():
    """Zero noise keeps the existing stochastic tempered-categorical path."""
    logits = torch.tensor([[1.0, 0.0]])
    n = 16384

    torch.manual_seed(5)
    tokens, _ = stochastic_sample_from_categorical(
        logits.expand(n, -1), temperature=0.5, noise_scale=0.0
    )
    measured = (tokens == 1).float().mean().item()
    assert abs(measured - torch.sigmoid(torch.tensor(-2.0)).item()) < 0.015

    # The direct categorical helper still accepts the same temperature.
    torch.manual_seed(5)
    direct_tokens, _ = sample_from_categorical(
        logits.expand(n, -1), temperature=0.5
    )
    assert (direct_tokens == 1).float().mean().item() == pytest.approx(
        measured, abs=0.02
    )
