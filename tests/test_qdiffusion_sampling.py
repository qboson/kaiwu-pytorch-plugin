"""Regression tests for QDiffusion logit filtering helpers."""

import torch

from kaiwu.torch_plugin.quantum_ai._qdiffusion_sampling import top_k_top_p_filtering


def test_top_k_top_p_filtering_leaves_input_untouched_and_supports_autograd():
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0]], requires_grad=True)
    before = logits.detach().clone()

    out = top_k_top_p_filtering(logits, top_k=2, top_p=1.0)

    expected = torch.tensor([[-float("inf"), 4.0, -float("inf"), 3.0]])
    torch.testing.assert_close(out, expected)
    assert torch.equal(logits.detach(), before)

    (out[0, 1] + out[0, 3]).backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad, torch.tensor([[0.0, 1.0, 0.0, 1.0]]))


def test_top_k_top_p_filtering_preserves_leading_shape_without_mutation():
    logits = torch.tensor([[[1.0, 4.0, 2.0, 3.0]], [[4.0, 1.0, 3.0, 2.0]]])
    before = logits.clone()

    out = top_k_top_p_filtering(logits, top_k=2, top_p=1.0)

    assert out.shape == logits.shape
    assert torch.equal(logits, before)
    torch.testing.assert_close(
        out,
        torch.tensor(
            [
                [[-float("inf"), 4.0, -float("inf"), 3.0]],
                [[4.0, -float("inf"), 3.0, -float("inf")]],
            ]
        ),
    )
