"""top_k_top_p_filtering must not modify the caller's logits tensor."""

import math

import torch

from kaiwu.torch_plugin.quantum_ai._qdiffusion_sampling import (
    top_k_top_p_filtering,
)


def test_top_k_filtering_leaves_input_unchanged():
    logits = torch.tensor([[3.0, 1.0, 2.0, 0.0]])
    original = logits.clone()

    filtered = top_k_top_p_filtering(logits, top_k=2, top_p=1.0)

    torch.testing.assert_close(logits, original)
    torch.testing.assert_close(
        filtered,
        torch.tensor([[3.0, -math.inf, 2.0, -math.inf]]),
    )


def test_top_p_filtering_leaves_input_unchanged():
    logits = torch.tensor([[5.0, 0.0, 0.0, 0.0]])
    original = logits.clone()

    filtered = top_k_top_p_filtering(logits, top_p=0.9)

    torch.testing.assert_close(logits, original)
    torch.testing.assert_close(
        filtered,
        torch.tensor([[5.0, -math.inf, -math.inf, -math.inf]]),
    )


def test_repeated_filtering_can_widen_top_k():
    """Entries removed by one call must survive for a later, wider call."""
    logits = torch.tensor([[3.0, 1.0, 2.0, 0.0]])

    top_k_top_p_filtering(logits, top_k=1, top_p=1.0)
    widened = top_k_top_p_filtering(logits, top_k=3, top_p=1.0)

    torch.testing.assert_close(
        widened,
        torch.tensor([[3.0, 1.0, 2.0, -math.inf]]),
    )


def test_non_contiguous_and_batched_inputs_are_not_modified():
    base = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    for logits in (base, base.transpose(0, 1)):
        original = logits.clone()
        filtered = top_k_top_p_filtering(logits, top_k=1, top_p=1.0)
        torch.testing.assert_close(logits, original)
        assert filtered.shape == logits.shape
        # Only the per-row maximum survives top_k=1.
        kept = torch.isfinite(filtered).sum(dim=-1)
        torch.testing.assert_close(kept, torch.ones_like(kept))


def test_no_op_and_oversized_top_k_return_equal_values():
    logits = torch.tensor([[1.0, -2.0, 0.5], [0.0, 0.0, 0.0]])
    original = logits.clone()

    for kwargs in ({"top_k": 0, "top_p": 1.0}, {"top_k": 99, "top_p": 1.0}):
        filtered = top_k_top_p_filtering(logits, **kwargs)
        torch.testing.assert_close(filtered, original)
        torch.testing.assert_close(logits, original)


def test_custom_filter_value_and_gradient_flow():
    logits = torch.tensor([[3.0, 1.0, 2.0]], requires_grad=True)

    filtered = top_k_top_p_filtering(
        logits, top_k=2, top_p=1.0, filter_value=-1e4
    )
    torch.testing.assert_close(
        filtered.detach(), torch.tensor([[3.0, -1e4, 2.0]])
    )

    filtered.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[1.0, 0.0, 1.0]]))
