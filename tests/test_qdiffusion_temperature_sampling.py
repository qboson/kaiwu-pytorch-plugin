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


@pytest.mark.parametrize(
    ("temperature", "noise_scale", "expected"),
    [(0.5, 1.0, 0.119203), (1.0, 1.0, 0.268941),
     (1.0, 0.5, 0.119203), (1.0, 2.0, 0.377541)],
)
def test_positive_temperature_matches_tempered_softmax_probabilities(
    temperature, noise_scale, expected
):
    """With positive noise, frequencies follow softmax(logits / (T * scale))."""
    logits = torch.tensor([[[1.0, 0.0]]])
    n = 65536

    torch.manual_seed(123)
    tokens, _ = stochastic_sample_from_categorical_n(
        logits, temperature=temperature, noise_scale=noise_scale, n=n
    )
    measured = (tokens == 1).float().mean().item()
    assert abs(measured - expected) < 0.01


@pytest.mark.parametrize("values", [
    [float("nan"), 0.0], [float("inf"), 0.0], [-float("inf"), -float("inf")],
])
def test_positive_temperature_rejects_invalid_rows(values):
    """Invalid rows must raise instead of returning a token with a NaN score."""
    with pytest.raises(ValueError):
        stochastic_sample_from_categorical(torch.tensor([values]), temperature=0.5)


@pytest.mark.parametrize(("temperature", "noise_scale"), [
    (float("inf"), 1.0), (1.0, float("inf")),
])
def test_positive_temperature_requires_finite_sampling_parameters(temperature, noise_scale):
    with pytest.raises(ValueError):
        stochastic_sample_from_categorical(
            torch.tensor([[1.0, 0.0]]), temperature=temperature, noise_scale=noise_scale
        )


@pytest.mark.parametrize(("dtype", "value", "temperature"), [
    (torch.float16, 200.0, 0.001),
    (torch.bfloat16, 1e38, 0.1),
    (torch.float32, 1e38, 0.1),
])
def test_positive_temperature_keeps_finite_confidence_for_large_logits(dtype, value, temperature):
    """A finite preferred logit must not overflow into a masked token."""
    logits = torch.tensor([[-float("inf"), value, 0.0]], dtype=dtype)
    tokens, scores = stochastic_sample_from_categorical_n(logits, temperature=temperature, n=32)
    assert tokens.eq(1).all()
    assert scores.dtype == dtype
    assert torch.isfinite(scores).all()


def test_large_temperature_scales_logits_before_their_difference_overflows():
    """Opposite finite FP32 extremes still have moderate tempered logit differences."""
    logits = torch.tensor([[3e38, -3e38]], dtype=torch.float32)
    torch.manual_seed(123)
    tokens, scores = stochastic_sample_from_categorical_n(logits, temperature=3e38, n=65536)
    assert torch.isfinite(scores).all()
    assert (tokens == 1).float().mean().item() == pytest.approx(0.119203, abs=0.01)


def test_positive_temperature_with_fp16_single_unmasked_token():
    """Low-precision random zeros must not invalidate the only legal token."""
    logits = torch.tensor([[-float("inf"), 0.0, -float("inf")]], dtype=torch.float16)
    torch.manual_seed(4321)
    tokens, scores = stochastic_sample_from_categorical_n(logits, temperature=0.5, n=8192)
    assert tokens.eq(1).all()
    assert scores.eq(0).all()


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
