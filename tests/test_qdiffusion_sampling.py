"""Numerical stability tests for QDiffusion sampling helpers."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SAMPLING_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/kaiwu/torch_plugin/quantum_ai/_qdiffusion_sampling.py"
)
_SPEC = importlib.util.spec_from_file_location("_qdiffusion_sampling", _SAMPLING_PATH)
_SAMPLING = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SAMPLING)

_sample_gumbel_noise = _SAMPLING._sample_gumbel_noise
stochastic_sample_from_categorical = _SAMPLING.stochastic_sample_from_categorical
stochastic_sample_from_categorical_n = _SAMPLING.stochastic_sample_from_categorical_n


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gumbel_noise_is_finite_and_reproducible_for_low_precision(dtype):
    reference = torch.empty((4096,), dtype=dtype)

    torch.manual_seed(2326)
    first = _sample_gumbel_noise(reference)
    torch.manual_seed(2326)
    second = _sample_gumbel_noise(reference)

    assert first.dtype == dtype
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_stochastic_categorical_sampling_handles_uniform_endpoints(monkeypatch, dtype):
    def rand_at_endpoints(size, *, device=None, dtype=None):
        uniform = torch.zeros(size, device=device, dtype=dtype)
        uniform[..., 1::2] = 1.0
        return uniform

    def rand_like_at_endpoint(reference):
        return torch.ones_like(reference)

    monkeypatch.setattr(torch, "rand", rand_at_endpoints)
    monkeypatch.setattr(torch, "rand_like", rand_like_at_endpoint)
    logits = torch.zeros((2, 4), dtype=dtype)

    tokens, scores = stochastic_sample_from_categorical(logits)
    candidate_tokens, candidate_scores = stochastic_sample_from_categorical_n(
        logits, n=3
    )

    assert tokens.shape == (2,)
    assert candidate_tokens.shape == (3, 2)
    assert scores.dtype == dtype
    assert candidate_scores.dtype == dtype
    assert torch.isfinite(scores).all()
    assert torch.isfinite(candidate_scores).all()
