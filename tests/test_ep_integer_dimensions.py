"""Invalid dimensions must not silently change an EP network."""
import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


@pytest.mark.parametrize("build, field", [
    (lambda: EPLinear(0, 2), "in_features"),
    (lambda: EPLinear(2, 3.9), "out_features"),
    (lambda: EPLinear(2, False), "out_features"),
    (lambda: EquilibriumPropagation(layer_sizes=[2, 3, 4.8]), "layer_sizes"),
    (lambda: EPConv2d((1, 4, 4), 0, 2), "out_channels"),
    (lambda: EPConv2d((0, 4, 4), 2, 1), "in_shape"),
    (lambda: EPConv2d((1, 4, 4), 2, 0), "kernel_size"),
    (lambda: EPConv2d((1, 4, 4), 2, 1, stride=0), "stride"),
    (lambda: EPConv2d((1, 4, 4), 2, 1, stride=1.5), "stride"),
    (lambda: EPConv2d((1, 4, 4), 2, 1, padding=-1), "padding"),
])
def test_invalid_geometry_is_rejected_before_initialization(build, field):
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match=field):
        build()
    assert torch.equal(state, torch.get_rng_state())


def test_numpy_integer_geometry_and_zero_padding():
    layer = EPConv2d((1, np.int64(4), 5), np.int32(2), 2, np.int64(2), np.int64(0))
    inputs = torch.arange(40.).reshape(2, 20)
    assert layer.out_shape == (2, 2, 2)
    torch.testing.assert_close(layer.drive(inputs), inputs @ layer.coupling())
