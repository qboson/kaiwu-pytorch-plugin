"""Deterministic tests for the executable QDEQ equilibrium/gradient check."""

import importlib.util
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qdeq"
    / "simple"
    / "equilibrium_check.py"
)


@pytest.fixture(scope="module", name="qdeq_check")
def load_example():
    """Load the example module without running its CLI entry point."""
    spec = importlib.util.spec_from_file_location("qdeq_equilibrium_check", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_sampler_matches_brute_force_ground_state(qdeq_check):
    """The enumerator returns every +-1 row and the true maximiser of s^T J s."""
    rng = np.random.default_rng(5)
    spins = 2
    matrix = rng.normal(size=(spins + 1, spins + 1))
    matrix = (matrix + matrix.T) / 2.0
    sampler = qdeq_check.ExactIsingSampler()

    pool = sampler.solve(matrix)
    ground = sampler.ground_state(matrix)

    assert pool.shape == (4, spins + 1)
    assert set(np.unique(pool[:, :spins]).tolist()) == {-1.0, 1.0}
    assert np.all(pool[:, -1] == 1.0)
    assert np.array_equal(ground, pool[0])

    energies = []
    for assignment in itertools.product([-1.0, 1.0], repeat=spins):
        state = np.array([*assignment, 1.0])
        energies.append(float(state @ matrix @ state))
    assert math.isclose(float(ground @ matrix @ ground), max(energies))


def test_forward_solve_matches_analytic_equilibrium(qdeq_check):
    """With one direction and two bits, the solve lands on z* = 1.5 / 0.5."""
    result = qdeq_check.run_check(seed=0)

    assert math.isclose(result["equilibrium"], 3.0, rel_tol=1e-5, abs_tol=1e-6)
    assert result["forward_steps"] == 1.0
    assert result["forward_residual"] <= 1e-6


def test_implicit_gradient_matches_analytic_with_jacobian_penalty(qdeq_check):
    """The backward gradient equals the analytic implicit gradient plus the
    regulariser term built from ``last_jac_loss``."""
    result = qdeq_check.run_check(seed=0)

    assert result["jac_loss"] > 0.0
    assert math.isfinite(result["jac_loss"])
    # d/dslope of z^2 = 2 * z * x / (1 - slope)^2 = 2 * 3 * 6.
    base_gradient = 2.0 * 3.0 * 6.0
    expected = base_gradient + 2.0 * result["jac_loss"]
    assert math.isclose(result["expected_gradient"], expected, rel_tol=1e-6)
    assert math.isclose(
        result["gradient"], result["expected_gradient"], rel_tol=1e-4, abs_tol=1e-5
    )


def test_single_sgd_step_matches_analytic_update(qdeq_check):
    """One SGD step moves the slope by -lr * gradient."""
    result = qdeq_check.run_check(seed=0)
    lr = qdeq_check.LEARNING_RATE

    assert result["slope_before"] == 0.5
    expected_after = 0.5 - lr * result["gradient"]
    assert math.isclose(result["slope_after"], expected_after, rel_tol=1e-6)
    assert math.isclose(
        result["slope_after"], result["expected_slope"], rel_tol=1e-5, abs_tol=1e-6
    )


def test_run_check_is_reproducible(qdeq_check):
    """The same seed reproduces every reported value exactly."""
    assert qdeq_check.run_check(seed=3) == qdeq_check.run_check(seed=3)


def test_main_prints_ok_and_reports_failure(qdeq_check, capsys):
    """The CLI exits 0 with the summary, and 1 when a check fails."""
    assert qdeq_check.main(["--seed", "0"]) == 0
    output = capsys.readouterr().out
    assert "equilibrium z*: 3.000000" in output
    assert "OK:" in output

    broken = dict(qdeq_check.run_check(seed=0))
    broken["gradient"] = -1.0
    original = qdeq_check.run_check
    qdeq_check.run_check = lambda seed=0: broken
    try:
        assert qdeq_check.main(["--seed", "0"]) == 1
    finally:
        qdeq_check.run_check = original
    assert "FAILED: gradient" in capsys.readouterr().out
