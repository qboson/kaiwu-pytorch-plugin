"""RBM field sums can change the minimum even with FP32 input and output."""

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
