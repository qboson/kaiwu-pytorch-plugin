"""Numerical and sampling contracts for Q-Diffusion Gumbel noise."""

import math

import pytest
import torch
from torch import nn

# These tests intentionally exercise the private shared numerical kernel.
from kaiwu.torch_plugin import _qdiffusion_sampling as sampling
from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


@pytest.mark.parametrize(
    ("reference_dtype", "noise_dtype"),
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
    ],
)
def test_gumbel_noise_uses_safe_dtype_and_preserves_layout(
    monkeypatch, reference_dtype, noise_dtype
):
    """Low-precision references draw noise directly in FP32."""
    reference = torch.empty((2, 3), dtype=reference_dtype)
    observed_dtypes = []

    def draw_uniform(tensor, *, dtype):
        observed_dtypes.append(dtype)
        return torch.full(tensor.shape, 0.5, dtype=dtype, device=tensor.device)

    monkeypatch.setattr(torch, "rand_like", draw_uniform)
    noise = sampling._sample_gumbel_like(reference)  # pylint: disable=protected-access

    assert observed_dtypes == [noise_dtype]
    assert noise.shape == reference.shape
    assert noise.device == reference.device
    assert noise.dtype == noise_dtype
    assert torch.isfinite(noise).all()


@pytest.mark.parametrize(
    ("reference_dtype", "noise_dtype"),
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
    ],
)
def test_gumbel_rng_consumption_matches_noise_precision(reference_dtype, noise_dtype):
    """Each call draws one uniform tensor at the selected noise precision."""
    reference = torch.empty((3, 5), dtype=reference_dtype)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        sampling._sample_gumbel_like(reference)  # pylint: disable=protected-access
        actual_state = torch.get_rng_state()
        torch.manual_seed(17)
        torch.rand_like(reference, dtype=noise_dtype)
        expected_state = torch.get_rng_state()

    torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("endpoint", [0.0, 1.0])
def test_gumbel_noise_is_finite_at_uniform_endpoints(monkeypatch, dtype, endpoint):
    """Exact zero and one draws are moved into the representable open interval."""
    reference = torch.empty((1, 2), dtype=dtype)

    def draw_uniform(tensor, *, dtype):
        return torch.full(tensor.shape, endpoint, dtype=dtype, device=tensor.device)

    monkeypatch.setattr(torch, "rand_like", draw_uniform)

    noise = sampling._sample_gumbel_like(reference)  # pylint: disable=protected-access

    assert torch.isfinite(noise).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("endpoint", [0.0, 1.0])
@pytest.mark.parametrize("operation", ["mask", "categorical", "multiple"])
def test_low_precision_call_sites_handle_endpoint_draws(
    monkeypatch, dtype, endpoint, operation
):
    """All three Gumbel users remain finite for rounded endpoint uniforms."""
    def draw_uniform(tensor, *, dtype):
        return torch.full(tensor.shape, endpoint, dtype=dtype, device=tensor.device)

    monkeypatch.setattr(torch, "rand_like", draw_uniform)
    if operation == "mask":
        scores = torch.tensor([[1.0, 2.0, 3.0]], dtype=dtype)
        result = sampling.topk_masking(
            scores, torch.tensor([[1]]), stochastic=True
        )
        assert result.dtype == torch.bool
        assert result.sum().item() == 1
    else:
        logits = torch.tensor([[[0.0, -1.0, 2.0]]], dtype=dtype)
        if operation == "multiple":
            tokens, log_scores = sampling.stochastic_sample_from_categorical_n(
                logits, temperature=1.0, n=3
            )
            assert tokens.shape == (3, 1, 1)
        else:
            tokens, log_scores = sampling.stochastic_sample_from_categorical(
                logits, temperature=1.0
            )
            assert tokens.shape == (1, 1)
        assert torch.isfinite(log_scores).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_scores_backpropagate_finite_gradients(dtype):
    """Promoted Gumbel noise keeps categorical score gradients connected."""
    logits = torch.tensor([[[0.2, -0.5, 1.0]]], dtype=dtype, requires_grad=True)
    torch.manual_seed(29)

    _, scores = sampling.stochastic_sample_from_categorical(
        logits, temperature=0.7
    )
    scores.sum().backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seed", [7, 37, 101])
def test_multi_candidate_noise_is_independent_and_seeded(dtype, seed):
    """Expanded candidate views receive independent reproducible noise draws."""
    logits = torch.zeros((2, 16, 4), dtype=dtype)
    expanded = logits.unsqueeze(0).expand(5, *logits.shape)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        first = sampling._sample_gumbel_like(expanded)  # pylint: disable=protected-access
        torch.manual_seed(seed)
        second = sampling._sample_gumbel_like(expanded)  # pylint: disable=protected-access

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert not torch.equal(first[0], first[1])
    assert not torch.equal(first[1], first[2])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_gumbel_samples_match_standard_distribution(dtype):
    """Moments, quantiles, and empirical CDF match Gumbel(0, 1)."""
    reference = torch.empty(40000, dtype=dtype)
    with torch.random.fork_rng():
        torch.manual_seed(43)
        samples = sampling._sample_gumbel_like(reference)  # pylint: disable=protected-access

    assert torch.isfinite(samples).all()
    assert abs(samples.mean().item() - 0.5772156649) < 0.03
    assert abs(samples.var(unbiased=False).item() - math.pi**2 / 6.0) < 0.08

    probabilities = torch.tensor([0.1, 0.5, 0.9], dtype=samples.dtype)
    expected_quantiles = -torch.log(-torch.log(probabilities))
    actual_quantiles = torch.quantile(samples, probabilities)
    torch.testing.assert_close(actual_quantiles, expected_quantiles, rtol=0, atol=0.07)

    points = torch.tensor([-4.0, -2.0, 0.0, 2.0, 5.0], dtype=samples.dtype)
    expected_cdf = torch.exp(-torch.exp(-points))
    empirical_cdf = (samples[:, None] <= points).to(samples.dtype).mean(dim=0)
    torch.testing.assert_close(empirical_cdf, expected_cdf, rtol=0, atol=0.012)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_full_precision_keeps_legacy_gumbel_results(dtype):
    """Ordinary FP32/FP64 draws retain the previous epsilon-guarded formula."""
    logits = torch.tensor([[[-1.0, 0.0, 2.0]]], dtype=dtype)
    with torch.random.fork_rng():
        torch.manual_seed(47)
        uniform = torch.rand_like(logits)
        noise = -torch.log(-torch.log(uniform + 1e-8) + 1e-8)
        expected_scores, expected_tokens = (logits + noise).log_softmax(-1).max(-1)
        torch.manual_seed(47)
        tokens, scores = sampling.stochastic_sample_from_categorical(
            logits, temperature=0.0
        )

    torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
    torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)


def test_nonstochastic_masking_does_not_advance_rng():
    """Deterministic remasking consumes no random numbers."""
    scores = torch.tensor([[0.1, 0.4, -0.2]])
    cutoff = torch.tensor([[1]])
    before = torch.get_rng_state().clone()

    sampling.topk_masking(scores, cutoff, stochastic=False)

    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)


class _HalfProposal(nn.Module):
    """CPU proposal with FP16 logits to exercise the public objective path."""

    def __init__(self):
        super().__init__()
        self.register_buffer("logits", torch.tensor(
            [0.0, 0.0, 0.0, 0.0, -1.0, 2.0, 1.0, -2.0], dtype=torch.float16
        ))

    def forward(self, tokens):
        """Return batch-and-sequence-expanded FP16 proposal logits."""
        return self.logits.expand(*tokens.shape, -1)


class _FiniteEnergy(EnergyModel):
    """Simple deterministic CPU energy scorer without a Kaiwu sampler."""

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        """Return a deterministic CPU score over non-padding token IDs."""
        del noisy_tokens
        return (candidate_tokens.to(torch.float32) * attention_mask).sum(
            dim=-1, keepdim=True
        )


def test_public_qdiffusion_objective_accepts_low_precision_proposals():
    """The public objective samples FP16 proposals with finite CPU energies."""
    model = QDiffusion(
        _HalfProposal(),
        _FiniteEnergy(),
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        QDiffusionConfig(
            num_diffusion_timesteps=4,
            num_candidates=3,
            proposal_temperature=1.0,
            disable_resample=True,
        ),
    )
    targets = torch.tensor([[1, 5, 2, 0]])
    torch.manual_seed(53)

    outputs = model.objective({"targets": targets})
    generated = model.generate(targets, max_steps=1)

    assert torch.isfinite(outputs["energy_objective"]).all()
    assert generated.shape == targets.shape
    torch.testing.assert_close(generated[:, [0, 2, 3]], targets[:, [0, 2, 3]])
