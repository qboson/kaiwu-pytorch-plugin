"""Exercise the MAIFS warm start using the supported SDK call signatures."""

import kaiwu as kw
import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


@pytest.fixture(autouse=True)
def preserve_numpy_seed():
    """Keep the MAIFS adapter's NumPy seeding local to each test."""
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def test_maifs_sa_uses_initial_mask_through_the_installed_sdk(monkeypatch):
    """Run the actual optimizer setup and intercept only annealing execution."""
    optimizer = kw.classical.SimulatedAnnealingOptimizer
    calls = []

    def single_process(instance, ising_matrix=None, init_solution=None, rand_seed=None):
        assert type(instance) is optimizer
        instance.set_matrix(ising_matrix)
        calls.append((instance.matrix.copy(), init_solution, rand_seed))
        # Return the starting solution when supplied and a different legal row
        # otherwise, so the public QUBO decoding is exercised in both cases.
        if init_solution is None:
            return np.array([[-1, -1, -1, 1]])
        return np.asarray(init_solution).reshape(1, -1)

    monkeypatch.setattr(optimizer, "single_process_solve", single_process)
    quadratic = np.diag([4.0, -4.0, 0.0])
    linear = np.array([-4.0, 4.0, -1.0])
    initial = np.array([1, 0, 1])
    result = qubo.solve_qubo(
        quadratic, linear, initial, solver="sa", rand_seed=37,
    )

    assert len(calls) == 1
    sdk_ising, start, seed = calls[0]
    np.testing.assert_array_equal(start, [1, -1, 1, 1])
    np.testing.assert_array_equal(result, initial)
    np.testing.assert_array_equal(initial, [1, 0, 1])
    assert seed == 37
    # The matrix still uses Kaiwu's symmetric negative energy convention.
    np.testing.assert_allclose(sdk_ising, sdk_ising.T)
    original_energy = 0.5 * (initial @ quadratic @ initial) + linear @ initial
    zero_spins = np.array([-1, -1, -1, 1])
    sdk_difference = -start @ sdk_ising @ start + zero_spins @ sdk_ising @ zero_spins
    assert sdk_difference == pytest.approx(original_energy)


def test_modern_sdk_multiprocess_sa_keeps_its_solver_dispatch(monkeypatch):
    """A multi-worker caller on the modern API still uses SDK dispatch."""
    calls = []

    class ModernSA:
        def __init__(self, *, size_limit, process_num):
            assert size_limit == 1
            assert process_num == 2

        def solve(self, ising_matrix=None, negtail_flip=True, sort_solutions=False):
            calls.append(ising_matrix.shape)
            return np.array([[1, -1, 1]])

        def single_process_solve(self, *args, **kwargs):
            pytest.fail("a request for multiple workers must not use a single worker")

    monkeypatch.setattr(kw.classical, "SimulatedAnnealingOptimizer", ModernSA)
    result = qubo.solve_qubo(
        np.eye(2), np.zeros(2), np.array([0, 1]), solver="sa", process_num=2,
    )
    np.testing.assert_array_equal(result, [1, 0])
    assert calls == [(3, 3)]
