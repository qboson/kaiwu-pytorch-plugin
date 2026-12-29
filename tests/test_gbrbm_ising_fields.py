"""Verify solver fields against energies at the Gaussian conditional means."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("gaussian_visible", [True, False])
@pytest.mark.parametrize(
    "weight,mean,bias",
    [
        (1 + 5 / 16384, -1 + 2**-24, 0.5 - 2**-23),
        (1 + 5 / 8192, 1 - 3 * 2**-24, -1.5 - 5 / 4096),
        (1.0, -0.5, 2**-27),
        (1.0, -0.5, -2**-27),
        (1.0, -0.5, 0.0),
    ],
)
def test_ising_field_preserves_conditional_energy_gap(gaussian_visible, weight, mean, bias):
    """Rounding before the terms cancel can swap the preferred bit or introduce a tie."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, is_visible_gaussian=gaussian_visible, device="cpu"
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
    assert matrix.dtype == np.float32
    spins = np.array([[-1.0, 1.0], [1.0, 1.0]])
    exported = -np.sum((spins @ matrix) * spins, axis=1)
    assert exported[0] - exported[1] == np.float32(energy[0] - energy[1])
