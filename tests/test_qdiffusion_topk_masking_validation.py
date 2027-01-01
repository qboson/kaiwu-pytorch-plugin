"""Regression tests for cutoff_len validation in QDiffusion topk_masking."""

import pytest
import torch

from kaiwu.torch_plugin.quantum_ai._qdiffusion_sampling import topk_masking


def test_topk_masking_rejects_non_tensor_inputs():
    """Non-tensor scores or cutoff_len should raise TypeError naming the argument."""
    scores = torch.tensor([[0.1, 0.5, 0.3, 0.9]])
    with pytest.raises(TypeError, match="cutoff_len"):
        topk_masking(scores, [[1]])
    with pytest.raises(TypeError, match="scores"):
        topk_masking([[0.1, 0.5, 0.3, 0.9]], torch.tensor([[1]]))


def test_topk_masking_rejects_invalid_scores_shape():
    """Scalar or zero-length scores should fail fast with ValueError."""
    with pytest.raises(ValueError, match="scores"):
        topk_masking(torch.tensor(1.0), torch.tensor(0))
    with pytest.raises(ValueError, match="scores"):
        topk_masking(torch.empty((2, 0)), torch.zeros((2, 1), dtype=torch.long))


@pytest.mark.parametrize(
    "bad_cutoff",
    [
        torch.tensor([1, 2], dtype=torch.long),
        torch.tensor([[1], [2], [0]], dtype=torch.long),
        torch.tensor([[1]], dtype=torch.long),
        torch.tensor([[1, 2], [0, 1]], dtype=torch.long),
        torch.tensor([[[1]], [[2]]], dtype=torch.long),
    ],
)
def test_topk_masking_rejects_wrong_cutoff_shape(bad_cutoff):
    """1-D, wrong-batch, broadcastable-batch, and wrong-trailing cutoffs must raise ValueError."""
    scores = torch.tensor([[0.1, 0.5, 0.3, 0.9], [0.8, 0.2, 0.4, 0.6]])
    with pytest.raises(ValueError, match="cutoff_len"):
        topk_masking(scores, bad_cutoff)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.bool],
)
def test_topk_masking_rejects_non_integer_cutoff_dtype(dtype):
    """Floating-point and boolean cutoff_len tensors must be rejected."""
    scores = torch.tensor([[0.1, 0.5, 0.3, 0.9], [0.8, 0.2, 0.4, 0.6]])
    bad_cutoff = torch.tensor([[1], [0]], dtype=dtype)
    with pytest.raises(ValueError, match="integer dtype"):
        topk_masking(scores, bad_cutoff)


@pytest.mark.parametrize(
    "values",
    [
        [[-1], [1]],
        [[4], [1]],
        [[0], [10]],
    ],
)
def test_topk_masking_rejects_out_of_bounds_cutoff_values(values):
    """Negative or >= seq_len cutoff values must raise ValueError with range info."""
    scores = torch.tensor([[0.1, 0.5, 0.3, 0.9], [0.8, 0.2, 0.4, 0.6]])
    bad_cutoff = torch.tensor(values, dtype=torch.long)
    with pytest.raises(ValueError, match=r"\[0, 3\]"):
        topk_masking(scores, bad_cutoff)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.int16, torch.uint8])
def test_topk_masking_accepts_valid_integer_cutoffs(dtype):
    """Valid integer cutoff tensors across integer dtypes produce exact lowest-k masks."""
    scores = torch.tensor([[0.1, 0.5, 0.3, 0.9], [0.8, 0.2, 0.4, 0.6]])
    cutoff_len = torch.tensor([[2], [1]], dtype=dtype)

    mask = topk_masking(scores, cutoff_len, stochastic=False)

    expected = torch.tensor(
        [[True, False, True, False], [False, True, False, False]],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected)


def test_topk_masking_handles_zero_cutoff_and_empty_batch():
    """Zero cutoffs mask nothing, and zero-row batches preserve shape cleanly."""
    scores = torch.tensor([[0.1, 0.5, 0.3, 0.9], [0.8, 0.2, 0.4, 0.6]])
    zero_cutoff = torch.zeros((2, 1), dtype=torch.long)
    mask = topk_masking(scores, zero_cutoff, stochastic=False)
    assert torch.equal(mask, torch.zeros_like(scores, dtype=torch.bool))

    empty_scores = torch.empty((0, 4), dtype=torch.float32)
    empty_cutoff = torch.empty((0, 1), dtype=torch.long)
    empty_mask = topk_masking(empty_scores, empty_cutoff, stochastic=False)
    assert empty_mask.shape == (0, 4)
    assert empty_mask.dtype == torch.bool
