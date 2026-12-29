"""RBM field rounding can change the minimum of the exported matrix."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


@pytest.mark.parametrize("transpose", [False, True])
def test_ising_bias_rounded_once(transpose):
    """A column sum and a bias each supply half an ulp to the same field."""
    gap = 2.0**-24
    weight = torch.tensor([[1.0, 1.0 + 2 * gap]], dtype=torch.float32)
    bias = torch.tensor([gap, -1.5, -1.5], dtype=torch.float32)
    if transpose:
        weight = weight.T
        bias = bias[[1, 2, 0]]
    model = RestrictedBoltzmannMachine(*weight.shape, weight, bias, device="cpu")
    matrix = model.get_ising_matrix()
    assert matrix.dtype == np.float32

    # Enumerate all eight binary states directly from the stored parameters.
    states = torch.cartesian_prod(*[torch.arange(2, dtype=torch.float64)] * 3)
    visible, hidden = states.split(weight.shape, dim=1)
    binary = -(states @ bias.double()) - ((visible @ weight.double()) * hidden).sum(1)
    spins = torch.cat((2 * states - 1, torch.ones_like(states[:, :1])), dim=1)
    energies = -((spins @ torch.from_numpy(matrix).double()) * spins).sum(1)
    torch.testing.assert_close(energies - energies[0], binary, rtol=0, atol=0)

    # This minimum drives a contrastive update of the weakly biased node.
    positive = states[[0, -1]].float()
    negative = states[energies.argmin()].unsqueeze(0).float()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
    model.objective(positive, negative).backward()
    optimizer.step()
    index = 2 if transpose else 0
    assert model.linear_bias[index].item() == gap - 0.0625


@pytest.mark.parametrize("weight,bias", [(1028, -1027), (1036, -1037)])
def test_scale_normal_half_parameters_before_rounding(weight, bias):
    """Both signs of a one-unit gap survive the conversion to spins."""
    unit = 2.0**-24
    model = RestrictedBoltzmannMachine(
        1, 1,
        torch.tensor([[weight * unit]], dtype=torch.float16),
        torch.tensor([bias * unit, 8192 * unit], dtype=torch.float16),
        device="cpu",
    )
    matrix = model.get_ising_matrix()
    assert matrix.dtype == np.float32
    assert model.quadratic_coef.dtype == model.linear_bias.dtype == torch.float16
    # Enumerate 00, 01, 10 and 11. The hidden unit is always on at the
    # minimum, so the visible bit is decided by weight + bias.
    spins = np.array([[-1, -1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, 1]], dtype=float)
    energy = -np.sum((spins @ matrix) * spins, axis=1)
    expected = np.array([0, -8192, -bias, -8192 - bias - weight])
    np.testing.assert_array_equal((energy - energy[0]) / unit, expected)
    assert energy.argmin() == expected.argmin()
