"""A flattened EP convolution must preserve sample boundaries."""

import pytest
import torch
from torch.nn import functional as F

from kaiwu.torch_plugin import EPConv2d


@pytest.mark.parametrize("batch,width", [(2, 6), (4, 2), (2, 0)])
def test_malformed_rows_cannot_be_repartitioned(batch, width):
    layer = EPConv2d((1, 2, 2), out_channels=2, kernel_size=1)
    with pytest.raises(ValueError, match="4 features per image"):
        layer(torch.ones(batch, width))


def test_flattened_and_image_batches_agree():
    layer = EPConv2d((1, 2, 2), out_channels=2, kernel_size=1)
    rows = torch.arange(24.0).reshape(3, 8)[:, ::2]
    images = rows.reshape(3, 1, 2, 2)
    reference = F.conv2d(images, layer.weight).flatten(1)
    torch.testing.assert_close(layer(rows), reference)
    torch.testing.assert_close(layer(images), reference)
    assert layer(rows[:0]).shape == (0, layer.out_features)
