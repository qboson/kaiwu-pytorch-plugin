"""Verify spatial EP parameters against direct convolution and Ising energies."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


def test_rectangular_dilated_convolution_matches_drive_and_dense_operator():
    layer = EPConv2d(
        (2, 6, 7), 3, (2, 3), stride=(2, 1), padding=(1, 2), dilation=(2, 1),
        dtype=torch.float64,
    )
    rows = torch.arange(3 * layer.in_features, dtype=torch.float64).reshape(3, -1) / 100
    expected = F.conv2d(
        rows.reshape(3, 2, 6, 7), layer.weight, stride=(2, 1),
        padding=(1, 2), dilation=(2, 1),
    )
    assert layer.out_shape == tuple(expected.shape[1:]) == (3, 3, 9)
    torch.testing.assert_close(layer.drive(rows), expected.flatten(1))
    torch.testing.assert_close(rows @ layer.coupling(), expected.flatten(1))


def test_rectangular_inner_layer_preserves_ising_objective():
    first = EPLinear(2, 12, dtype=torch.float64)
    second = EPConv2d((1, 3, 4), 1, (2, 3), dilation=(1, 1), dtype=torch.float64)
    model = EquilibriumPropagation([first, second])
    inputs = torch.tensor([[0.2, -0.1], [0.2, -0.1]], dtype=torch.float64)
    states = [torch.ones(2, layer.out_features, dtype=torch.float64) for layer in model.layers]
    states[0][1, ::2] = -1
    states[1][1, 1::2] = -1
    matrix = model.ising_matrix(inputs[0])
    spins = torch.cat((*states, torch.ones(2, 1, dtype=torch.float64)), dim=1).numpy()
    actual = -np.einsum("bi,ij,bj->b", spins, matrix, spins)
    np.testing.assert_allclose(actual, model.energy(inputs, states).detach().numpy(), atol=1e-12)


@pytest.mark.parametrize("kwargs, name", [
    ({"kernel_size": (3,)}, "kernel_size"),
    ({"stride": (0, 1)}, "stride"),
    ({"padding": (-1, 0)}, "padding"),
    ({"dilation": (1, 0)}, "dilation"),
])
def test_invalid_spatial_arguments_fail_early(kwargs, name):
    configuration = {"kernel_size": 2, **kwargs}
    with pytest.raises(ValueError, match=name):
        EPConv2d((1, 4, 5), 2, **configuration)
