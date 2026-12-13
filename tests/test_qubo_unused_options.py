"""Fixed-option QUBO solvers should not silently ignore a misspelled budget."""

from unittest.mock import Mock

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


def solve(backend, **kwargs):
    return qubo.solve_qubo(np.zeros((2, 2)), np.ones(2), np.zeros(2),
                           solver=backend, **kwargs)


@pytest.mark.parametrize("backend, typo", [
    ("local_search", "max_iters"), ("kaiwu_cim", "sample_numbers"),
    ("kaiwu_cim", "precision_steps"),
])
def test_unknown_option_rejected_before_dispatch(monkeypatch, backend, typo):
    solver = Mock(return_value=np.ones((1, 3)))
    monkeypatch.setattr(qubo, "_solve_ising_" + backend, solver)
    with pytest.raises(ValueError, match=typo):
        solve(backend, **{typo: 10})
    solver.assert_not_called()


def test_numeric_cim_and_sdk_sa_options(monkeypatch):
    solver = Mock(return_value=np.ones((1, 3)))
    monkeypatch.setattr(qubo, "_solve_ising_kaiwu_cim", solver)
    monkeypatch.setattr(qubo, "_solve_ising_sa", solver)
    options = {"sample_number": "3", "cleanup_records": False, "max_bits": "512"}
    solve("kaiwu_cim", **options)
    assert solver.call_args.kwargs["sample_number"] == 3
    assert solver.call_args.kwargs["max_bits"] == 512
    assert solver.call_args.kwargs["cleanup_records"] is False
    assert options["sample_number"] == "3"
    solve("sa", alpha=0.99, size_limit=4)
    assert solver.call_args.kwargs["alpha"] == 0.99
    assert solver.call_args.kwargs["size_limit"] == 4
