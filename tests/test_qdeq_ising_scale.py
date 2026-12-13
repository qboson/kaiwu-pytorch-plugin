"""Regressions for the scale of the QDEQ coefficient sampler's input."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qdeq import QDEQ, QDEQConfig, _sample_coefficients
import kaiwu.torch_plugin.quantum_ai.qdeq as qdeq_module


class QuantizedSampler:
    """Use a fixed 1/127 coefficient step and break ties in solver row order."""

    def solve(self, matrix):
        self.matrix = matrix.copy()
        rows = np.array([[1.0, 1.0], [-1.0, 1.0]])
        quantized = np.rint(matrix * 127)
        energies = np.einsum("bi,ij,bj->b", rows, quantized, rows)
        return rows[[energies.argmax()]]


@pytest.mark.parametrize("scale", [1.0, 1e-8, 1e-12])
def test_coefficient_solver_preserves_contrast_at_small_residuals(scale):
    sampler = QuantizedSampler()
    config = QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=1.0)
    direction = torch.tensor([[1.0]], dtype=torch.float64)
    residual = torch.tensor([scale], dtype=torch.float64)

    coeff = _sample_coefficients(direction, residual, scale, sampler, config)

    assert np.abs(sampler.matrix).max() == 1.0
    np.testing.assert_array_equal(coeff, [-scale])


def test_zero_ising_matrix_remains_finite():
    sampler = QuantizedSampler()
    config = QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=1.0)
    direction = torch.zeros(1, 1, dtype=torch.float64)

    _sample_coefficients(direction, torch.ones(1, dtype=torch.float64), 1.0, sampler, config)

    np.testing.assert_array_equal(sampler.matrix, np.zeros((2, 2)))


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, np.nan])
def test_nonfinite_ising_matrix_does_not_reach_sampler(monkeypatch, bad_value):
    class ForbiddenSampler:
        def solve(self, matrix):
            pytest.fail("non-finite coefficients must not reach the sampler")

    matrix = np.array([[0.0, bad_value], [bad_value, 0.0]])
    monkeypatch.setattr(qdeq_module, "qubo_matrix_to_ising_matrix", lambda _: (matrix, 0))
    config = QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=1.0)
    direction = torch.tensor([[1.0]], dtype=torch.float64)
    residual = torch.ones(1, dtype=torch.float64)

    assert _sample_coefficients(direction, residual, 1.0, ForbiddenSampler(), config) is None


def test_finite_large_inputs_do_not_send_overflowed_coefficients_to_sampler():
    class ForbiddenSampler:
        def solve(self, matrix):
            pytest.fail("overflowed coefficients must not reach the sampler")

    direction = torch.tensor([[1.0]], dtype=torch.float64)
    residual = torch.tensor([1e155], dtype=torch.float64)
    config = QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        result = _sample_coefficients(direction, residual, 1e155, ForbiddenSampler(), config)
    assert result is None


def test_forward_uses_descent_step_with_quantized_sampler():
    class ConstantLayer(torch.nn.Module):
        def forward(self, state, inputs):
            return inputs

    sampler = QuantizedSampler()
    config = QDEQConfig(
        f_thres=1, f_eps=1e-12, stop_mode="abs", num_basis=1, coeff_bits=1, coeff_range=1.0,
    )
    model = QDEQ(ConstantLayer(), sampler, config)
    inputs = torch.tensor([[1e-8]], dtype=torch.float64)

    with torch.no_grad():
        model(inputs)

    # The coefficient choice is observable in the residual of the accepted state.
    assert model.get_last_stats()["forward_residual"] < 0.1 * inputs.item()
