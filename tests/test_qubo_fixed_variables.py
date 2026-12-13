"""Compare substitution to direct scoring of every feasible assignment."""
from itertools import product

import numpy as np
import pytest

from kaiwu.torch_plugin import optimization
from kaiwu.torch_plugin.optimization.qubo import solve_qubo


def energy(q, c, states):
    return 0.5 * ((states @ q) * states).sum(axis=-1) + states @ c


def test_all_subproblems_include_both_cross_terms_and_diagonal():
    rng = np.random.default_rng(28)
    q, c = rng.normal(size=(4, 4)), rng.normal(size=4)
    for pattern in product([-1, 0, 1], repeat=4):
        plan = optimization.reduce_qubo(q, c, pattern)
        free = [i for i, bit in enumerate(pattern) if bit == -1]
        np.testing.assert_array_equal(plan.free, free)
        candidates = np.array(list(product([0, 1], repeat=len(free))))
        full = np.tile(pattern, (len(candidates), 1))
        full[:, free] = candidates
        np.testing.assert_array_equal(plan.expand(candidates), full)
        np.testing.assert_array_equal(plan.expand(candidates[0]), full[0])
        np.testing.assert_allclose(energy(q, c, full),
                                   energy(plan.quadratic, plan.linear, candidates) + plan.offset,
                                   atol=1e-12)


def test_fixed_neighbour_changes_the_local_optimum():
    plan = optimization.reduce_qubo([[0, -8], [0, 0]], [1, 3], [1, -1])
    result = solve_qubo(plan.quadratic, plan.linear, np.array([0]))
    np.testing.assert_array_equal(plan.expand(result), [1, 1])
    with pytest.raises(ValueError):
        plan.expand([0.5])
    with pytest.raises(ValueError):
        plan.expand([])
    with pytest.raises(ValueError):
        optimization.reduce_qubo([[1]], [1], [0.25])
