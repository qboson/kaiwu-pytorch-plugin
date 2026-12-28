"""CPU regression contracts for QDiffusion sampling and filtering helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)
from kaiwu.torch_plugin.quantum_ai._qdiffusion_sampling import (
    restore_candidate_context,
    sample_from_categorical,
    stochastic_sample_from_categorical,
    stochastic_sample_from_categorical_n,
    top_k_top_p_filtering,
)


class _DummyProposal(nn.Module):
    """Deterministic proposal backbone for CPU QDiffusion integration checks."""

    def __init__(self, vocab_size: int = 10, preferred_token: int = 6) -> None:
        super().__init__()
        logits = torch.full((vocab_size,), -4.0)
        logits[preferred_token] = 6.0
        logits[preferred_token + 1] = 2.0
        self.register_buffer("logits", logits)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(*tokens.shape, -1).clone()


class _DummyEnergy(EnergyModel):
    """Minimal differentiable energy model for CPU integration checks."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.05))

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del noisy_tokens
        return (candidate_tokens * attention_mask).float().sum(dim=-1, keepdim=True) * self.scale


def _fp32_nucleus_reference(
    logits: torch.Tensor,
    *,
    top_k: int = 0,
    top_p: float = 0.95,
    filter_value: float = -float("inf"),
) -> torch.Tensor:
    """Reference FP32 filtering evaluated on the exact input values."""
    return top_k_top_p_filtering(
        logits.to(dtype=torch.float32),
        top_k=top_k,
        top_p=top_p,
        filter_value=filter_value,
    )


class TestTopPUnitOvershoot:
    """Regression tests for Bug 1: top_p=1.0 cumsum overshoot dropping valid tokens."""

    @staticmethod
    def _overshoot_logits() -> torch.Tensor:
        """Construct the 26-token FP32 tensor whose softmax cumsum exceeds 1.0."""
        return torch.cat(
            [torch.linspace(0.0, 0.2, 23, dtype=torch.float32), torch.tensor([-12.0, -13.0, -14.0])]
        )

    def test_top_p_one_preserves_all_finite_tokens_1d(self) -> None:
        logits = self._overshoot_logits()
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=1.0)

        assert filtered.shape == logits.shape
        assert filtered.dtype == logits.dtype
        assert torch.isfinite(filtered).all()
        torch.testing.assert_close(filtered, logits, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("shape", [(2, 26), (2, 3, 26)])
    def test_top_p_one_preserves_all_finite_tokens_multidim(self, shape: tuple[int, ...]) -> None:
        base = self._overshoot_logits()
        logits = base.expand(*shape).clone()
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=1.0)

        assert filtered.shape == shape
        assert torch.isfinite(filtered).all()
        torch.testing.assert_close(filtered, logits, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize(
        "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
    )
    def test_top_p_one_preserves_finite_tokens_across_dtypes(self, dtype: torch.dtype) -> None:
        logits = self._overshoot_logits().to(dtype=dtype)
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=1.0)

        assert filtered.dtype == dtype
        assert torch.isfinite(filtered).all()
        torch.testing.assert_close(filtered, logits, rtol=0.0, atol=0.0)

    def test_top_p_one_preserves_preexisting_negative_inf_masks_only(self) -> None:
        logits = self._overshoot_logits().unsqueeze(0).repeat(2, 1)
        logits[0, 0] = -float("inf")
        logits[1, -2] = -float("inf")
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=1.0)

        assert torch.equal(torch.isfinite(filtered), torch.isfinite(logits))
        assert torch.equal(filtered, logits)

    @pytest.mark.parametrize("top_k", [1, 10, 25, 26, 40])
    def test_top_p_one_with_top_k_never_drops_extra_tokens(self, top_k: int) -> None:
        logits = self._overshoot_logits()
        filtered = top_k_top_p_filtering(logits, top_k=top_k, top_p=1.0)

        expected_kept = min(top_k, logits.numel())
        assert int(torch.isfinite(filtered).sum().item()) == expected_kept
        kept_indices = torch.where(torch.isfinite(filtered))[0]
        expected_indices = torch.topk(logits, expected_kept).indices.sort().values
        assert torch.equal(kept_indices, expected_indices)

    def test_top_p_integer_one_disables_nucleus_truncation(self) -> None:
        logits = self._overshoot_logits()
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=1)

        assert torch.isfinite(filtered).all()
        torch.testing.assert_close(filtered, logits, rtol=0.0, atol=0.0)

    def test_top_p_one_large_uniform_vocab_keeps_every_token(self) -> None:
        logits = torch.zeros((2, 4096), dtype=torch.bfloat16)
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=1.0)

        assert filtered.dtype == torch.bfloat16
        assert torch.isfinite(filtered).all()


class TestNucleusLowPrecisionDrift:
    """Regression tests for Bug 2: BF16/FP16 softmax+cumsum nucleus cutoff drift."""

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_skewed_tail_cutoff_matches_fp32_reference(self, dtype: torch.dtype) -> None:
        logits = torch.cat([torch.tensor([0.0]), torch.full((4096,), -8.3)]).to(dtype=dtype)
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=0.95)
        reference = _fp32_nucleus_reference(logits, top_k=0, top_p=0.95)

        assert filtered.dtype == dtype
        assert filtered.shape == logits.shape
        assert torch.equal(torch.isfinite(filtered), torch.isfinite(reference))
        kept = torch.isfinite(filtered)
        torch.testing.assert_close(filtered[kept], logits[kept], rtol=0.0, atol=0.0)

    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
    )
    def test_large_uniform_distribution_keeps_exact_nucleus_count(
        self, dtype: torch.dtype
    ) -> None:
        logits = torch.zeros(20000, dtype=dtype)
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=0.5)

        assert filtered.dtype == dtype
        assert int(torch.isfinite(filtered).sum().item()) == 10001

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_batched_heterogeneous_rows_match_fp32_masks(self, dtype: torch.dtype) -> None:
        row_skewed = torch.cat([torch.tensor([0.0]), torch.full((2047,), -7.5)])
        row_uniform = torch.zeros(2048)
        row_peaked = torch.cat([torch.tensor([5.0, 2.0, 1.0]), torch.full((2045,), -6.0)])
        row_masked = row_skewed.clone()
        row_masked[1:512] = -float("inf")

        logits = torch.stack([row_skewed, row_uniform, row_peaked, row_masked], dim=0).to(
            dtype=dtype
        )
        logits_3d = logits.reshape(2, 2, 2048)

        filtered = top_k_top_p_filtering(logits_3d, top_k=0, top_p=0.9)
        reference = _fp32_nucleus_reference(logits_3d, top_k=0, top_p=0.9)

        assert filtered.dtype == dtype
        assert filtered.shape == (2, 2, 2048)
        assert torch.equal(torch.isfinite(filtered), torch.isfinite(reference))

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_combined_top_k_and_top_p_matches_fp32_mask(self, dtype: torch.dtype) -> None:
        torch.manual_seed(17)
        logits = torch.randn((3, 512), dtype=torch.float32).to(dtype=dtype)

        filtered = top_k_top_p_filtering(logits, top_k=128, top_p=0.85)
        reference = _fp32_nucleus_reference(logits, top_k=128, top_p=0.85)

        assert filtered.dtype == dtype
        assert torch.equal(torch.isfinite(filtered), torch.isfinite(reference))

    def test_fp64_retains_double_precision_without_fp32_downcast(self) -> None:
        # Three logits whose exact FP64 probs are [0.5, 0.25, 0.25] perturbed by 1e-10
        # so cumulative_probs[0] is strictly > 0.5 in FP64 but rounds to 0.5 in FP32.
        p0 = 0.5 + 1e-10
        p1 = 0.25 - 0.5e-10
        p2 = 0.25 - 0.5e-10
        logits_f64 = torch.tensor([p0, p1, p2], dtype=torch.float64).log()
        filtered = top_k_top_p_filtering(logits_f64, top_k=0, top_p=0.5)

        assert filtered.dtype == torch.float64
        # Because cumulative_probs[0] > 0.5 in FP64, token 0 stays and token 1 is masked.
        assert torch.isfinite(filtered).tolist() == [True, False, False]

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_non_contiguous_logits_preserve_values_and_cutoff(self, dtype: torch.dtype) -> None:
        base = torch.arange(24, dtype=torch.float32).reshape(6, 4).to(dtype=dtype)
        non_contig = base.t()
        assert not non_contig.is_contiguous()

        filtered = top_k_top_p_filtering(non_contig, top_k=4, top_p=0.9)
        reference = _fp32_nucleus_reference(non_contig, top_k=4, top_p=0.9)

        assert filtered.shape == non_contig.shape
        assert filtered.dtype == dtype
        assert torch.equal(torch.isfinite(filtered), torch.isfinite(reference))

    @pytest.mark.parametrize(
        ("top_k", "top_p"),
        [(0, 1.0), (2, 1.0), (0, 0.8), (3, 0.8)],
    )
    def test_autograd_flows_to_unmasked_logits_only(self, top_k: int, top_p: float) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]], dtype=torch.float32, requires_grad=True)
        filtered = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)

        kept_mask = torch.isfinite(filtered)
        loss = filtered.masked_fill(~kept_mask, 0.0).sum()
        loss.backward()

        assert logits.grad is not None
        torch.testing.assert_close(logits.grad, kept_mask.to(dtype=logits.dtype))

    def test_single_token_vocab_and_empty_batch_edge_shapes(self) -> None:
        single_vocab = torch.tensor([[2.5], [-1.0]], dtype=torch.float32)
        out_single = top_k_top_p_filtering(single_vocab, top_k=1, top_p=1e-6)
        torch.testing.assert_close(out_single, single_vocab)

        empty_batch = torch.empty((0, 5), dtype=torch.bfloat16)
        out_empty = top_k_top_p_filtering(empty_batch, top_k=2, top_p=0.9)
        assert out_empty.shape == (0, 5)
        assert out_empty.dtype == torch.bfloat16

    def test_top_k_ties_and_tiny_top_p_keep_top_token(self) -> None:
        tied = torch.tensor([[5.0, 3.0, 3.0, 1.0]])
        out_tied = top_k_top_p_filtering(tied, top_k=2, top_p=1.0)
        assert torch.isfinite(out_tied).tolist() == [[True, True, True, False]]

        distinct = torch.tensor([[1.0, 4.0, 2.0, 0.0]])
        out_tiny_p = top_k_top_p_filtering(distinct, top_k=0, top_p=1e-6)
        assert torch.isfinite(out_tiny_p).tolist() == [[False, True, False, False]]


class TestTopKTopPValidation:
    """Regression tests for Bug 3 (Issue #739): strict validation in top_k_top_p_filtering."""

    @pytest.mark.parametrize("bad_top_k", [-1, -2, -100])
    def test_negative_top_k_raises_value_error(self, bad_top_k: int) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        with pytest.raises(ValueError, match="top_k"):
            top_k_top_p_filtering(logits, top_k=bad_top_k, top_p=1.0)

    @pytest.mark.parametrize("bad_top_k", [True, False, 1.5, 0.0, "2", None])
    def test_non_integer_or_bool_top_k_raises_type_error(self, bad_top_k: object) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        with pytest.raises(TypeError, match="top_k"):
            top_k_top_p_filtering(logits, top_k=bad_top_k, top_p=1.0)  # type: ignore[arg-type]

    def test_numpy_integer_top_k_is_accepted(self) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        filtered = top_k_top_p_filtering(logits, top_k=np.int64(2), top_p=1.0)  # type: ignore[arg-type]
        assert torch.isfinite(filtered).tolist() == [[True, True, False, False]]

    @pytest.mark.parametrize(
        "bad_top_p",
        [0, 0.0, -1e-6, -0.5, -float("inf"), 1.0001, 1.5, float("inf"), float("nan")],
    )
    def test_out_of_range_or_non_finite_top_p_raises_value_error(self, bad_top_p: float) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        with pytest.raises(ValueError, match="top_p"):
            top_k_top_p_filtering(logits, top_k=0, top_p=bad_top_p)

    @pytest.mark.parametrize("bad_top_p", [True, False, "0.95", None])
    def test_non_real_or_bool_top_p_raises_type_error(self, bad_top_p: object) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        with pytest.raises(TypeError, match="top_p"):
            top_k_top_p_filtering(logits, top_k=0, top_p=bad_top_p)  # type: ignore[arg-type]

    def test_numpy_scalar_top_p_is_accepted(self) -> None:
        logits = torch.tensor([[4.0, 1.0, 0.0, -2.0]])
        filtered = top_k_top_p_filtering(logits, top_k=0, top_p=np.float32(0.9))  # type: ignore[arg-type]
        assert filtered.shape == logits.shape
        assert torch.isfinite(filtered)[0, 0].item()

    @pytest.mark.parametrize("bad_filter_value", [float("nan"), float("inf")])
    def test_invalid_filter_value_raises_value_error(self, bad_filter_value: float) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        with pytest.raises(ValueError, match="filter_value"):
            top_k_top_p_filtering(logits, top_k=2, top_p=1.0, filter_value=bad_filter_value)

    @pytest.mark.parametrize("bad_filter_value", [True, False, "-inf", None])
    def test_non_real_or_bool_filter_value_raises_type_error(
        self, bad_filter_value: object
    ) -> None:
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        with pytest.raises(TypeError, match="filter_value"):
            top_k_top_p_filtering(
                logits, top_k=2, top_p=1.0, filter_value=bad_filter_value  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("finite_fill", [-1e4, 0.0])
    def test_finite_filter_value_replaces_removed_entries(self, finite_fill: float) -> None:
        logits = torch.tensor([[5.0, 4.0, 1.0, 0.0]])
        filtered = top_k_top_p_filtering(logits, top_k=2, top_p=1.0, filter_value=finite_fill)
        torch.testing.assert_close(filtered, torch.tensor([[5.0, 4.0, finite_fill, finite_fill]]))

    @pytest.mark.parametrize(
        "bad_logits",
        [
            torch.tensor(1.0),
            torch.empty((0,), dtype=torch.float32),
            torch.empty((2, 0), dtype=torch.float32),
            torch.empty((2, 3, 0), dtype=torch.float32),
        ],
    )
    def test_degenerate_logits_shape_raises_value_error(self, bad_logits: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="logits"):
            top_k_top_p_filtering(bad_logits, top_k=0, top_p=0.95)

    @pytest.mark.parametrize(
        "bad_logits",
        [
            torch.tensor([[1, 2, 3]], dtype=torch.long),
            torch.tensor([[True, False]], dtype=torch.bool),
            [[1.0, 2.0]],
            np.array([[1.0, 2.0]], dtype=np.float32),
            None,
        ],
    )
    def test_non_floating_or_non_tensor_logits_raises_type_error(
        self, bad_logits: object
    ) -> None:
        with pytest.raises(TypeError, match="logits"):
            top_k_top_p_filtering(bad_logits, top_k=0, top_p=0.95)  # type: ignore[arg-type]


class TestSampleFromCategoricalTemperature:
    """Regression tests for Bug 4: temperature validation and greedy/stochastic semantics."""

    @pytest.mark.parametrize(
        "bad_temperature",
        [-1.0, -1e-6, -float("inf"), float("inf"), float("nan")],
    )
    def test_invalid_temperature_values_raise_value_error(self, bad_temperature: float) -> None:
        logits = torch.tensor([[-10.0, 10.0]])
        with pytest.raises(ValueError, match="temperature"):
            sample_from_categorical(logits, temperature=bad_temperature)

    @pytest.mark.parametrize("bad_temperature", [True, False, None, "1.0"])
    def test_invalid_temperature_types_raise_type_error(self, bad_temperature: object) -> None:
        logits = torch.tensor([[-10.0, 10.0]])
        with pytest.raises(TypeError, match="temperature"):
            sample_from_categorical(logits, temperature=bad_temperature)  # type: ignore[arg-type]

    @pytest.mark.parametrize("zero_temp", [0, 0.0, np.float32(0.0)])
    @pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 4, 5)])
    def test_zero_temperature_preserves_greedy_argmax_and_scores(
        self, zero_temp: float, shape: tuple[int, ...]
    ) -> None:
        torch.manual_seed(3)
        logits = torch.randn(shape, dtype=torch.float32)
        expected_scores, expected_tokens = logits.log_softmax(dim=-1).max(dim=-1)

        tokens, scores = sample_from_categorical(logits, temperature=zero_temp)

        assert tokens.shape == shape[:-1]
        assert scores.shape == shape[:-1]
        assert torch.equal(tokens, expected_tokens)
        torch.testing.assert_close(scores, expected_scores, rtol=0.0, atol=0.0)

    def test_zero_temperature_handles_negative_inf_masked_logits(self) -> None:
        logits = torch.tensor(
            [
                [-float("inf"), 1.5, -float("inf"), 3.5],
                [2.0, -float("inf"), -float("inf"), -1.0],
            ]
        )
        tokens, scores = sample_from_categorical(logits, temperature=0.0)

        assert tokens.tolist() == [3, 0]
        assert torch.isfinite(scores).all()
        expected_scores, _ = logits.log_softmax(dim=-1).max(dim=-1)
        torch.testing.assert_close(scores, expected_scores)

    def test_positive_temperature_favors_high_logits_and_matches_categorical_log_prob(
        self,
    ) -> None:
        torch.manual_seed(11)
        logits = torch.tensor([[-10.0, 10.0]]).expand(64, 2).clone()
        tokens, scores = sample_from_categorical(logits, temperature=1.0)

        assert (tokens == 1).all()
        expected_dist = torch.distributions.Categorical(logits=logits)
        torch.testing.assert_close(scores, expected_dist.log_prob(tokens))

    def test_positive_temperature_respects_negative_inf_masks(self) -> None:
        torch.manual_seed(19)
        logits = torch.tensor([[-float("inf"), 0.5, 1.0, -float("inf")]]).expand(64, 4).clone()
        tokens, scores = sample_from_categorical(logits, temperature=0.7)

        assert ((tokens == 1) | (tokens == 2)).all()
        assert torch.isfinite(scores).all()
        expected_dist = torch.distributions.Categorical(logits=logits.div(0.7))
        torch.testing.assert_close(scores, expected_dist.log_prob(tokens))

    def test_temperature_scaling_controls_concentration(self) -> None:
        logits = torch.tensor([[0.0, 1.0, 2.0]]).expand(256, 3).clone()
        torch.manual_seed(23)
        cold_tokens, _ = sample_from_categorical(logits, temperature=0.05)
        torch.manual_seed(23)
        warm_tokens, _ = sample_from_categorical(logits, temperature=5.0)

        assert int((cold_tokens == 2).sum().item()) > int((warm_tokens == 2).sum().item())

    @pytest.mark.parametrize(
        "bad_logits",
        [torch.tensor(0.5), torch.empty((2, 0), dtype=torch.float32)],
    )
    def test_invalid_logits_shape_raises_value_error(self, bad_logits: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="logits"):
            sample_from_categorical(bad_logits, temperature=1.0)

    def test_non_floating_logits_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="logits"):
            sample_from_categorical(torch.tensor([[1, 2]]), temperature=1.0)


class TestStochasticCategoricalSampling:
    """Regression tests for Bug 5: n and noise_scale validation in stochastic sampling."""

    @pytest.mark.parametrize("bad_n", [-1, -5, 0])
    def test_invalid_n_values_raise_value_error(self, bad_n: int) -> None:
        logits = torch.tensor([[0.0, 5.0]])
        with pytest.raises(ValueError, match="n must be >= 1"):
            stochastic_sample_from_categorical_n(logits, temperature=0.0, noise_scale=0.0, n=bad_n)

    @pytest.mark.parametrize("bad_n", [True, False, 1.5, 0.0, None, "2"])
    def test_invalid_n_types_raise_type_error(self, bad_n: object) -> None:
        logits = torch.tensor([[0.0, 5.0]])
        with pytest.raises(TypeError, match="n must be an integer"):
            stochastic_sample_from_categorical_n(
                logits, temperature=0.0, noise_scale=0.0, n=bad_n  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "bad_noise_scale",
        [-1.0, -1e-6, -float("inf"), float("inf"), float("nan")],
    )
    def test_invalid_noise_scale_values_raise_value_error(self, bad_noise_scale: float) -> None:
        logits = torch.tensor([[0.0, 5.0]])
        with pytest.raises(ValueError, match="noise_scale"):
            stochastic_sample_from_categorical(logits, temperature=0.0, noise_scale=bad_noise_scale)
        with pytest.raises(ValueError, match="noise_scale"):
            stochastic_sample_from_categorical_n(
                logits, temperature=0.0, noise_scale=bad_noise_scale, n=2
            )

    @pytest.mark.parametrize("bad_noise_scale", [True, False, None, "1.0"])
    def test_invalid_noise_scale_types_raise_type_error(self, bad_noise_scale: object) -> None:
        logits = torch.tensor([[0.0, 5.0]])
        with pytest.raises(TypeError, match="noise_scale"):
            stochastic_sample_from_categorical(
                logits, temperature=0.0, noise_scale=bad_noise_scale  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="noise_scale"):
            stochastic_sample_from_categorical_n(
                logits, temperature=0.0, noise_scale=bad_noise_scale, n=2  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "bad_temperature",
        [-1.0, float("inf"), float("nan")],
    )
    def test_invalid_temperature_fails_before_consuming_rng(self, bad_temperature: float) -> None:
        logits = torch.tensor([[0.0, 5.0]])
        torch.manual_seed(101)
        before_single = torch.get_rng_state()
        with pytest.raises(ValueError, match="temperature"):
            stochastic_sample_from_categorical(logits, temperature=bad_temperature, noise_scale=1.0)
        assert torch.equal(torch.get_rng_state(), before_single)

        before_multi = torch.get_rng_state()
        with pytest.raises(ValueError, match="temperature"):
            stochastic_sample_from_categorical_n(
                logits, temperature=bad_temperature, noise_scale=1.0, n=4
            )
        assert torch.equal(torch.get_rng_state(), before_multi)

    def test_invalid_n_fails_before_consuming_rng(self) -> None:
        logits = torch.tensor([[0.0, 5.0]])
        torch.manual_seed(102)
        before = torch.get_rng_state()
        with pytest.raises(ValueError, match="n must be >= 1"):
            stochastic_sample_from_categorical_n(logits, temperature=1.0, noise_scale=1.0, n=-1)
        assert torch.equal(torch.get_rng_state(), before)

    @pytest.mark.parametrize("n", [1, 3, 5, np.int64(2)])
    @pytest.mark.parametrize("shape", [(4,), (2, 4), (2, 3, 4)])
    def test_valid_n_returns_expected_candidate_leading_axis(
        self, n: int, shape: tuple[int, ...]
    ) -> None:
        torch.manual_seed(7)
        logits = torch.randn(shape, dtype=torch.float32)
        tokens, scores = stochastic_sample_from_categorical_n(
            logits, temperature=0.5, noise_scale=0.5, n=n  # type: ignore[arg-type]
        )

        expected_shape = (int(n), *shape[:-1])
        assert tokens.shape == expected_shape
        assert scores.shape == expected_shape
        assert torch.isfinite(scores).all()
        assert ((tokens >= 0) & (tokens < shape[-1])).all()

    @pytest.mark.parametrize("zero_noise", [0, 0.0])
    def test_zero_noise_and_zero_temperature_match_greedy_decoding(
        self, zero_noise: float
    ) -> None:
        logits = torch.tensor([[1.0, 4.0, 2.0], [5.0, 0.0, -1.0]])
        expected_tokens, expected_scores = sample_from_categorical(logits, temperature=0.0)

        tok_single, score_single = stochastic_sample_from_categorical(
            logits, temperature=0.0, noise_scale=zero_noise
        )
        assert torch.equal(tok_single, expected_tokens)
        torch.testing.assert_close(score_single, expected_scores)

        tok_multi, score_multi = stochastic_sample_from_categorical_n(
            logits, temperature=0.0, noise_scale=zero_noise, n=3
        )
        assert tok_multi.shape == (3, 2)
        for idx in range(3):
            assert torch.equal(tok_multi[idx], expected_tokens)
            torch.testing.assert_close(score_multi[idx], expected_scores)

    def test_positive_noise_respects_negative_inf_masks_and_diversifies_flat_logits(self) -> None:
        torch.manual_seed(29)
        logits = torch.tensor([[-float("inf"), 0.0, 0.0, 0.0, -float("inf")]])
        tokens, scores = stochastic_sample_from_categorical_n(
            logits, temperature=0.0, noise_scale=1.0, n=32
        )

        assert ((tokens >= 1) & (tokens <= 3)).all()
        assert torch.isfinite(scores).all()
        assert len(set(tokens.flatten().tolist())) > 1


class TestRestoreCandidateContext:
    """Regression tests for Bug 6: shape/broadcasting and boolean-mask validation."""

    def test_rejects_silent_batch_broadcast_from_noisy_and_mask(self) -> None:
        noisy = torch.tensor([[1, 2, 3, 4]])
        cands = torch.full((3, 2, 4), 9)
        mask = torch.tensor([[False, True, True, False]])
        with pytest.raises(ValueError, match="candidate_tokens shape"):
            restore_candidate_context(noisy, cands, mask)

    def test_rejects_silent_batch_broadcast_from_candidates(self) -> None:
        noisy = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        cands = torch.full((1, 2, 4), 99)
        mask = torch.ones((3, 4), dtype=torch.bool)
        with pytest.raises(ValueError, match="candidate_tokens shape"):
            restore_candidate_context(noisy, cands, mask)

    def test_rejects_silent_sequence_broadcast_from_candidates(self) -> None:
        noisy = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        cands = torch.full((2, 2, 1), 9)
        mask = torch.ones((2, 4), dtype=torch.bool)
        with pytest.raises(ValueError, match="candidate_tokens shape"):
            restore_candidate_context(noisy, cands, mask)

    def test_rejects_silent_sequence_broadcast_from_noisy(self) -> None:
        noisy = torch.tensor([[1], [5]])
        cands = torch.full((2, 2, 4), 9)
        mask = torch.ones((2, 4), dtype=torch.bool)
        with pytest.raises(ValueError, match="editable_token_mask shape"):
            restore_candidate_context(noisy, cands, mask)

    @pytest.mark.parametrize("bad_mask_shape", [(1, 4), (2, 1), (3, 4), (2, 5)])
    def test_rejects_mismatched_or_broadcastable_mask_shape(
        self, bad_mask_shape: tuple[int, int]
    ) -> None:
        noisy = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        cands = torch.full((2, 2, 4), 9)
        mask = torch.ones(bad_mask_shape, dtype=torch.bool)
        with pytest.raises(ValueError, match="editable_token_mask shape"):
            restore_candidate_context(noisy, cands, mask)

    @pytest.mark.parametrize("bad_dtype", [torch.long, torch.int32, torch.uint8, torch.float32])
    def test_rejects_non_boolean_mask_dtype(self, bad_dtype: torch.dtype) -> None:
        noisy = torch.tensor([[1, 2, 3, 4]])
        cands = torch.full((1, 2, 4), 9)
        mask = torch.tensor([[0, 1, 1, 0]], dtype=bad_dtype)
        with pytest.raises(TypeError, match="torch.bool"):
            restore_candidate_context(noisy, cands, mask)

    def test_rejects_wrong_tensor_ranks(self) -> None:
        valid_noisy = torch.tensor([[1, 2, 3, 4]])
        valid_cands = torch.full((1, 2, 4), 9)
        valid_mask = torch.tensor([[False, True, True, False]])

        with pytest.raises(ValueError, match="noisy_tokens must be a 2D tensor"):
            restore_candidate_context(torch.tensor([1, 2, 3, 4]), valid_cands, valid_mask)
        with pytest.raises(ValueError, match="noisy_tokens must be a 2D tensor"):
            restore_candidate_context(valid_noisy.unsqueeze(0), valid_cands, valid_mask)
        with pytest.raises(ValueError, match="candidate_tokens must be a 3D tensor"):
            restore_candidate_context(valid_noisy, torch.full((1, 4), 9), valid_mask)
        with pytest.raises(ValueError, match="candidate_tokens must be a 3D tensor"):
            restore_candidate_context(valid_noisy, valid_cands.unsqueeze(0), valid_mask)
        with pytest.raises(ValueError, match="editable_token_mask must be a 2D tensor"):
            restore_candidate_context(valid_noisy, valid_cands, valid_mask.squeeze(0))
        with pytest.raises(ValueError, match="editable_token_mask must be a 2D tensor"):
            restore_candidate_context(valid_noisy, valid_cands, valid_mask.unsqueeze(1))

    def test_rejects_non_tensor_inputs(self) -> None:
        valid_noisy = torch.tensor([[1, 2, 3, 4]])
        valid_cands = torch.full((1, 2, 4), 9)
        valid_mask = torch.tensor([[False, True, True, False]])

        with pytest.raises(TypeError, match="noisy_tokens"):
            restore_candidate_context([[1, 2, 3, 4]], valid_cands, valid_mask)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="candidate_tokens"):
            restore_candidate_context(valid_noisy, [[[9, 9, 9, 9]]], valid_mask)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="editable_token_mask"):
            restore_candidate_context(valid_noisy, valid_cands, [[False, True, True, False]])  # type: ignore[arg-type]

    @pytest.mark.parametrize("token_dtype", [torch.int64, torch.int32])
    def test_exact_shapes_restore_fixed_context_without_mutating_inputs(
        self, token_dtype: torch.dtype
    ) -> None:
        noisy = torch.tensor([[1, 3, 3, 2, 0], [1, 3, 5, 2, 0]], dtype=token_dtype)
        cands = torch.tensor(
            [
                [[9, 6, 7, 9, 9], [8, 5, 6, 8, 8]],
                [[7, 8, 9, 7, 7], [6, 9, 8, 6, 6]],
            ],
            dtype=token_dtype,
        )
        mask = torch.tensor(
            [
                [False, True, True, False, False],
                [False, True, False, False, False],
            ],
            dtype=torch.bool,
        )
        noisy_before = noisy.clone()
        cands_before = cands.clone()

        restored = restore_candidate_context(noisy, cands, mask)
        expected = torch.tensor(
            [
                [[1, 6, 7, 2, 0], [1, 5, 6, 2, 0]],
                [[1, 8, 5, 2, 0], [1, 9, 5, 2, 0]],
            ],
            dtype=token_dtype,
        )
        assert restored.dtype == token_dtype
        assert torch.equal(restored, expected)
        assert torch.equal(noisy, noisy_before)
        assert torch.equal(cands, cands_before)

    def test_unit_singleton_and_all_true_all_false_masks(self) -> None:
        noisy_1 = torch.tensor([[4]])
        cands_1 = torch.tensor([[[7]]])
        assert torch.equal(
            restore_candidate_context(noisy_1, cands_1, torch.tensor([[True]])),
            torch.tensor([[[7]]]),
        )
        assert torch.equal(
            restore_candidate_context(noisy_1, cands_1, torch.tensor([[False]])),
            torch.tensor([[[4]]]),
        )


class TestQDiffusionSamplingIntegration:
    """End-to-end CPU sanity checks ensuring QDiffusion works with updated helpers."""

    @pytest.mark.parametrize("resample_top_p", [0.95, 1.0])
    @pytest.mark.parametrize("proposal_temperature", [0.0, 0.5])
    @pytest.mark.parametrize("proposal_noise_scale", [0.0, 1.0])
    def test_generate_and_objective_end_to_end(
        self,
        resample_top_p: float,
        proposal_temperature: float,
        proposal_noise_scale: float,
    ) -> None:
        torch.manual_seed(42)
        model = QDiffusion(
            proposal_model=_DummyProposal(),
            energy_model=_DummyEnergy(),
            token_spec=SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4),
            config=QDiffusionConfig(
                num_candidates=2,
                proposal_temperature=proposal_temperature,
                proposal_noise_scale=proposal_noise_scale,
                resample_top_p=resample_top_p,
                resample_ratio=0.25,
                disable_resample=False,
            ),
        )
        inputs = torch.tensor([[1, 6, 6, 6, 5, 2, 0], [1, 3, 3, 5, 6, 2, 0]])

        state = model.generate(inputs, max_steps=1, return_state=True)
        out_tokens = state["output_tokens"]
        assert out_tokens.shape == inputs.shape
        assert torch.isfinite(state["output_scores"]).all()
        # Structural BOS/EOS/PAD tokens stay restored.
        assert torch.equal(out_tokens[:, 0], inputs[:, 0])
        assert torch.equal(out_tokens[:, -2:], inputs[:, -2:])

        obj = model.objective({"targets": inputs})
        assert torch.isfinite(obj["energy_objective"]).all()
