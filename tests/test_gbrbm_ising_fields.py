"""Verify solver fields against energies at the Gaussian conditional means."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("gaussian_visible", [True, False])
@pytest.mark.parametrize(
    "dtype,weight,mean,bias",
    [
        (torch.float32, 1 + 5 / 16384, -1 + 2**-24, 0.5 - 2**-23),
        (torch.float32, 1 + 5 / 8192, 1 - 3 * 2**-24, -1.5 - 5 / 4096),
        (torch.float32, 1.0, -0.5, 2**-27),
        (torch.float32, 1.0, -0.5, -2**-27),
        (torch.float32, 1.0, -0.5, 0.0),
        (torch.float16, 47 / 32, -179 / 128, 999 / 1024),
        (torch.bfloat16, 25 / 16, -11 / 8, 119 / 128),
    ],
)
def test_ising_field_preserves_conditional_energy_gap(
    gaussian_visible, dtype, weight, mean, bias
):
    """Rounding before the terms cancel can swap the preferred bit or introduce a tie."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, is_visible_gaussian=gaussian_visible, dtype=dtype, device="cpu"
    )
    with torch.no_grad():
        model.quadratic_coef.fill_(weight)
        model.mu.fill_(mean)
        model.linear_bias.fill_(bias)
        model.log_var.zero_()

    # Integrating out the Gaussian adds the same constant to the energy
    # at each conditional mean. Evaluate both states in double precision.
    bits = np.array([0.0, 1.0])
    values = mean + weight * bits
    energy = 0.5 * (values - mean)**2 - bits * (weight * values + bias)
    matrix = model.get_ising_matrix()
    assert matrix.dtype == (np.float16 if dtype == torch.float16 else np.float32)
    spins = np.array([[-1.0, 1.0], [1.0, 1.0]])
    exported = -np.sum((spins @ matrix) * spins, axis=1)
    assert exported[0] - exported[1] == np.float32(energy[0] - energy[1])


def test_bfloat16_pair_does_not_cancel_the_reference_field():
    """Keeping only the reference field wide still ties the two best states."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 2, dtype=torch.bfloat16, device="cpu"
    )
    weight = torch.tensor([[7, 7], [22, -21]]) / 16
    mean = torch.tensor([13, -16]) / 16
    bias = torch.tensor([8, -65 / 64])
    with torch.no_grad():
        model.quadratic_coef.copy_(weight)
        model.mu.copy_(mean)
        model.linear_bias.copy_(bias)
        model.log_var.zero_()

    bits = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float64)
    values = mean + bits @ weight.double().T
    costs = 0.5 * (values - mean).square().sum(1)
    costs -= ((values @ weight.double() + bias) * bits).sum(1)
    assert costs.argmin().item() == 2
    assert (costs[3] - costs[2]).item() == 1 / 256

    matrix = model.get_ising_matrix()
    assert matrix.dtype == np.float32
    spins = np.column_stack((2 * bits.numpy() - 1, np.ones(4)))
    exported = -np.sum((spins @ matrix) * spins, axis=1)
    np.testing.assert_array_equal(exported - exported[0], (costs - costs[0]).numpy())
