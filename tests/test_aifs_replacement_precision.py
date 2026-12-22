"""Regression tests for broadcast replacement gradients in feature selection."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


def make_selector(axis):
    """Keep the first feature and learn the replacement for the second."""
    selector = FeatureSelectionWrapper(
        nn.Identity(), 2, input_feature_axis=axis, learnable_replacement=True
    )
    selector.mask[1] = 0
    return selector


def squared_error(prediction, target):
    """Compute the sum in FP32 so only the broadcast gradient can overflow."""
    return (prediction.float() - target).square().sum()


def test_fp16_channel_replacement_survives_optimizer_steps():
    """Each local derivative is 8, but the channel sum exceeds FP16 range."""
    selector = make_selector(1)
    optimizer = torch.optim.SGD(selector.parameters(), lr=2**-16)
    features = torch.zeros(8, 2, 32, 32, dtype=torch.float16)
    batches = [(features, torch.full(features.shape, -4.0))]

    loss = selector.fit_weights(batches, squared_error, optimizer)
    assert loss == 262144.0
    torch.testing.assert_close(selector.replacement.grad, torch.tensor([0.0, 65536.0]))
    torch.testing.assert_close(selector.replacement, torch.tensor([0.0, -1.0]))

    assert selector.fit_weights(batches, squared_error, optimizer) == 204800.0
    torch.testing.assert_close(selector.replacement, torch.tensor([0.0, -1.75]))
    masked = selector(features)
    assert masked.dtype == features.dtype
    torch.testing.assert_close(masked[:, 0], features[:, 0])
    torch.testing.assert_close(masked[:, 1], -torch.ones_like(features[:, 1]) * 1.75)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_sequence_replacement_keeps_odd_gradient_sum(dtype):
    """257 and 2049 round down in BF16 and FP16 respectively."""
    selector = make_selector(-1)
    length = 257 if dtype == torch.bfloat16 else 2049
    features = torch.ones(1, length, 2, dtype=dtype, requires_grad=True)
    result = selector(features)
    result.float().sum().backward()
    torch.testing.assert_close(selector.replacement.grad, torch.tensor([0.0, float(length)]))
    expected = torch.tensor([1.0, 0.0], dtype=dtype).expand_as(features)
    torch.testing.assert_close(features.grad, expected)
    with torch.no_grad():
        torch.testing.assert_close(selector(features), result)


def test_fractional_mask_retains_feature_dtype_and_gradients():
    """An explicit soft mask still interpolates and participates in autograd."""
    selector = make_selector(-1).double()
    with torch.no_grad():
        selector.replacement.copy_(torch.tensor([2.0, -2.0]))
    features = torch.tensor([[6.0, 2.0]], dtype=torch.float16, requires_grad=True)
    mask = torch.tensor([0.25, 0.75], requires_grad=True)
    result = selector.apply_mask(features, mask)
    torch.testing.assert_close(result, torch.tensor([[3.0, 1.0]], dtype=features.dtype))
    result.sum().backward()
    torch.testing.assert_close(selector.replacement.grad, torch.tensor([0.75, 0.25]).double())
    torch.testing.assert_close(mask.grad, torch.tensor([4.0, 4.0]))
    torch.testing.assert_close(features.grad, mask.detach().half().unsqueeze(0))
