"""Regression tests for non-mutating top-k/top-p filtering."""

import pytest
import torch

from kaiwu.torch_plugin._qdiffusion_sampling import top_k_top_p_filtering


def test_top_k_top_p_filtering_does_not_mutate_input_logits():
    """Verify top-k filtering leaves contiguous input logits unmodified."""
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0], [0.5, -1.0, 2.5, 1.5]])
    snapshot = logits.clone()

    filtered = top_k_top_p_filtering(logits, top_k=2, top_p=1.0)

    assert torch.equal(logits, snapshot)
    assert torch.isfinite(filtered[0, 1]) and torch.isfinite(filtered[0, 3])
    assert filtered[0, 0] == -float("inf") and filtered[0, 2] == -float("inf")


def test_top_k_top_p_filtering_preserves_autograd_for_leaf_logits():
    """Verify top-k and top-p filtering support leaf tensors requiring grad."""
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0]], requires_grad=True)

    filtered = top_k_top_p_filtering(logits, top_k=2, top_p=0.9)
    kept_sum = torch.where(torch.isfinite(filtered), filtered, 0.0).sum()
    kept_sum.backward()

    assert logits.grad is not None
    assert torch.equal(logits.grad, torch.tensor([[0.0, 1.0, 0.0, 1.0]]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_top_k_top_p_filtering_preserves_shape_and_dtype(dtype):
    """Verify filtering preserves input shape, dtype, and non-mutation across dtypes."""
    logits = torch.tensor([[[1.0, 3.0, 2.0, 0.0]]], dtype=dtype)
    snapshot = logits.clone()

    filtered = top_k_top_p_filtering(logits, top_k=2, top_p=0.95)

    assert filtered.shape == logits.shape
    assert filtered.dtype == dtype
    assert torch.equal(logits, snapshot)
