"""A mask refresh may occur before backpropagation into upstream layers."""

import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def test_two_forward_masks_reach_their_own_upstream_gradients():
    upstream = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        upstream.weight.copy_(torch.eye(2))
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=2)
    buffer = selector.mask
    first = torch.tensor([[2., 3.]])
    second = torch.tensor([[5., 7.]])
    first_loss = selector(upstream(first)).sum()
    selector.update_mask(
        [(torch.ones(1, 2), torch.tensor([[1., 0.]]))], nn.MSELoss()
    )
    assert selector.mask is buffer
    torch.testing.assert_close(buffer, torch.tensor([1., 0.]))
    second_loss = selector(upstream(second)).sum()
    (first_loss + second_loss).backward()
    torch.testing.assert_close(upstream.weight.grad, torch.tensor([[7., 10.], [2., 3.]]))


def test_external_soft_mask_remains_differentiable():
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=2)
    soft = torch.tensor([0.25, 0.75], requires_grad=True)
    x = torch.tensor([[2., 4.]], requires_grad=True)
    selector.apply_mask(x, soft).sum().backward()
    torch.testing.assert_close(soft.grad, x.detach()[0])
    torch.testing.assert_close(x.grad, soft.detach()[None])


def test_replacement_gradient_uses_mask_from_forward():
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=2, learnable_replacement=True)
    selector.mask.copy_(torch.tensor([1., 0.]))
    output = selector(torch.ones(3, 2))
    selector.mask.fill_(1)
    output.sum().backward()
    torch.testing.assert_close(selector.replacement.grad, torch.tensor([0., 3.]))
