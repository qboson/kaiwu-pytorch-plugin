"""Ising conversion must not overflow before submitting finite BM coefficients."""

import itertools

import numpy as np
import pytest
import torch

from kaiwu.classical import BruteForceOptimizer
from kaiwu.torch_plugin import BoltzmannMachine


class RecordingBruteForce:
    """Keep the actual solver input while using the SDK's exact optimizer."""

    def __init__(self):
        self.matrices = []

    def solve(self, matrix):
        self.matrices.append(matrix.copy())
        return BruteForceOptimizer().solve(matrix)


def binary_energy(model, states):
    """Independent float64 sums over binary biases and upper-triangle pairs."""
    bias = model.linear_bias.detach().double().cpu().numpy()
    weights = model.quadratic_coef.detach().double().cpu().numpy()
    energy = -(states * bias).sum(axis=1)
    for first, second in itertools.combinations(range(model.num_nodes), 2):
        energy -= weights[first, second] * states[:, first] * states[:, second]
    return energy


def assert_equivalent_energies(model, matrix, visible=()):
    """All state-energy differences must agree with the converted Hamiltonian."""
    hidden = np.array(list(itertools.product((0.0, 1.0),
                                            repeat=model.num_nodes - len(visible))))
    states = np.column_stack([np.tile(visible, (len(hidden), 1)), hidden])
    expected = binary_energy(model, states)
    spins = np.column_stack([2 * hidden - 1, np.ones(len(hidden))])
    actual = -np.einsum("bi,ij,bj->b", spins, matrix, spins)
    np.testing.assert_allclose(actual - actual[0], expected - expected[0],
                               rtol=1e-6, atol=1e-8)
    return expected.min()


@pytest.mark.parametrize("conditioned", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_conversion_preserves_exact_minimum(dtype, conditioned):
    offset = int(conditioned)
    weights = torch.zeros(3 + offset, 3 + offset, dtype=dtype)
    weights[offset, offset + 1:] = 40000.0
    bias = torch.tensor([0.0] * offset + [-60000.0, -30000.0, -30000.0], dtype=dtype)
    model = BoltzmannMachine(3 + offset, quadratic_coef=weights,
                             linear_bias=bias, device=torch.device("cpu"))
    previous = {key: value.clone() for key, value in model.state_dict().items()}
    sampler = RecordingBruteForce()
    visible = (1.0,) if conditioned else ()

    if conditioned:
        samples = model.condition_sample(sampler, torch.ones(1, 1, dtype=dtype), dtype=dtype)
        torch.testing.assert_close(samples[:, :1], torch.ones_like(samples[:, :1]))
    else:
        samples = model.sample(sampler)

    matrix = sampler.matrices[0]
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    minimum = assert_equivalent_energies(model, matrix, visible)
    energies = binary_energy(model, samples.double().numpy())
    np.testing.assert_array_equal(energies, np.full(len(samples), minimum))
    assert minimum == 0.0
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, previous[key], rtol=0, atol=0)


@pytest.mark.parametrize("dtype,autocast", [(torch.float16, False), (torch.float32, True)])
def test_conditional_drive_is_computed_before_low_precision_overflow(dtype, autocast):
    weights = torch.zeros(4, 4, dtype=dtype)
    weights[:2, 2] = 40000.0
    hidden_bias = -60000.0 if dtype == torch.float16 else -90000.0
    model = BoltzmannMachine(4, quadratic_coef=weights,
                             linear_bias=torch.tensor([0.0, 0.0, hidden_bias, -1.0],
                                                      dtype=dtype),
                             device=torch.device("cpu"))
    visible = torch.ones(1, 2, dtype=dtype)
    sampler = RecordingBruteForce()

    with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
        samples = model.condition_sample(sampler, visible, dtype=dtype)
        assert torch.is_autocast_enabled("cpu") == autocast

    matrix = sampler.matrices[0]
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    minimum = assert_equivalent_energies(model, matrix, (1.0, 1.0))
    np.testing.assert_array_equal(binary_energy(model, samples.double().numpy()),
                                  np.full(len(samples), minimum))
    torch.testing.assert_close(samples[:, :2], visible.expand(len(samples), -1))


@pytest.mark.parametrize("dtype,numpy_dtype", [(torch.float32, np.float32),
                                              (torch.float64, np.float64)])
def test_normal_precision_conversion_retains_dtype_and_values(dtype, numpy_dtype):
    weights = torch.tensor([[0.0, 0.5 + 2.0 ** -30, -0.25],
                            [0.0, 0.0, 0.75], [0.0, 0.0, 0.0]], dtype=dtype)
    model = BoltzmannMachine(3, quadratic_coef=weights,
                             linear_bias=torch.tensor([0.25, -0.5, 0.125], dtype=dtype),
                             device=torch.device("cpu"))

    matrix = model.get_ising_matrix()
    sampler = RecordingBruteForce()
    model.condition_sample(sampler, torch.tensor([[0.0]], dtype=dtype), dtype=dtype)

    assert matrix.dtype == sampler.matrices[0].dtype == numpy_dtype
    assert_equivalent_energies(model, matrix)
    assert_equivalent_energies(model, sampler.matrices[0], (0.0,))
    assert matrix[0, 1] == weights[0, 1].item() / 8


def test_conversion_preserves_symmetric_coefficient_override():
    class ScaledModel(BoltzmannMachine):
        def symmetrized_quadratic_coef(self):
            return 2 * super().symmetrized_quadratic_coef()

    model = ScaledModel(2, quadratic_coef=torch.tensor([[0.0, 0.25], [0.0, 0.0]],
                                                      dtype=torch.float16),
                        linear_bias=torch.zeros(2, dtype=torch.float16),
                        device=torch.device("cpu"))

    matrix = model.get_ising_matrix()

    np.testing.assert_array_equal(matrix, [[0.0, 0.0625, 0.0625],
                                          [0.0625, 0.0, 0.0625],
                                          [0.0625, 0.0625, 0.0]])
