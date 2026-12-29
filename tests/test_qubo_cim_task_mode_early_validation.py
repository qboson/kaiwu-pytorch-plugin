"""Regression tests for validating CIM task_mode before PrecisionSplitExplorer.search."""

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


def test_solve_ising_kaiwu_cim_validates_task_mode_before_precision_search(monkeypatch):
    """Invalid task_mode must fail before expensive PrecisionSplitExplorer.search runs."""
    search_called = False

    def _fail_if_called(self, ising_matrix):
        del self, ising_matrix
        nonlocal search_called
        search_called = True
        raise AssertionError("PrecisionSplitExplorer.search should not run on invalid task_mode")

    monkeypatch.setattr(qubo.PrecisionSplitExplorer, "search", _fail_if_called)

    mat = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=float)
    with pytest.raises(ValueError):
        qubo._solve_ising_kaiwu_cim(mat, task_mode="invalid_mode_xyz")
    assert not search_called
