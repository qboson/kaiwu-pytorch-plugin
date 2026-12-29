"""Multi-candidate kaiwu_cim responses must return the lowest-energy restored state."""

from pathlib import Path
from types import SimpleNamespace

import kaiwu
import numpy as np
import pytest

from kaiwu.torch_plugin.aifs import qubo


def _run_offline_cim(monkeypatch, tmp_path, raw_rows, *, restore_fn=None):
    """Run solve_qubo(..., solver='kaiwu_cim') against a stubbed CIM pool."""
    recorded = {}

    class StubExplorer:
        def __init__(self, **kwargs):
            pass

        def search(self, matrix):
            return SimpleNamespace(split_matrix=matrix)

        def restore_solution(self, solution):
            if restore_fn is not None:
                return restore_fn(solution)
            return solution

    class StubCIM:
        def __init__(self, **kwargs):
            recorded["kwargs"] = dict(kwargs)
            recorded["job_dir"] = Path(kaiwu.common.CheckpointManager.save_dir)

        def solve(self, matrix):
            return np.asarray(raw_rows)

    monkeypatch.setattr(qubo, "PrecisionSplitExplorer", StubExplorer)
    monkeypatch.setattr(kaiwu.cim, "CIMOptimizer", StubCIM)
    monkeypatch.setattr(kaiwu.common.CheckpointManager, "save_dir", None)

    # Objective: 0.5 * x^T Q x + l^T x
    # [0, 0] -> 0.0
    # [1, 0] -> 0.5 * 1.0 - 2.0 = -1.5 (unique minimum)
    # [0, 1] -> 0.5 * 2.0 + 0.5 = +1.5
    # [1, 1] -> 0.5 * (1.0 + 0.5 + 2.0) - 1.5 = +0.25
    selected = qubo.solve_qubo(
        np.array([[1.0, 0.25], [0.25, 2.0]]),
        np.array([-2.0, 0.5]),
        np.ones(2, dtype=int),
        solver="kaiwu_cim",
        sample_number=len(raw_rows),
        save_dir=tmp_path,
        cleanup_records=True,
    )
    return selected, recorded


def test_kaiwu_cim_selects_lowest_energy_candidate_across_multiple_samples(
    monkeypatch, tmp_path
):
    """When sample_number > 1, a better later candidate must not be discarded."""
    # Row 0 decodes to [0, 1] (energy +1.5), row 1 to [1, 1] (+0.25),
    # row 2 to [1, 0] (-1.5, optimal).
    rows = np.array(
        [
            [-1, 1, 1],
            [1, 1, 1],
            [1, -1, 1],
        ]
    )
    selected, recorded = _run_offline_cim(monkeypatch, tmp_path, rows)

    assert recorded["kwargs"]["sample_number"] == 3
    assert selected.tolist() == [1, 0]
    assert not recorded["job_dir"].exists()


def test_kaiwu_cim_handles_negative_gauge_optimal_candidate(monkeypatch, tmp_path):
    """Gauge-flipped optimal spins (-s) have the same energy and must still win."""
    # Row 0 -> [0, 0] (0.0); row 1 -> [-1, 1, -1] (negative gauge of [1, 0], -1.5).
    rows = np.array(
        [
            [-1, -1, 1],
            [-1, 1, -1],
        ]
    )
    selected, _ = _run_offline_cim(monkeypatch, tmp_path, rows)
    assert selected.tolist() == [1, 0]


def test_kaiwu_cim_rejects_invalid_later_candidate_before_cleanup(
    monkeypatch, tmp_path
):
    """Validation must check every restored candidate before deleting job records."""
    rows = np.array(
        [
            [1, -1, 1],
            [0, 1, 1],  # invalid spin 0 in second candidate
        ]
    )
    with pytest.raises(RuntimeError, match="spin solution must contain only -1/1 values"):
        _run_offline_cim(monkeypatch, tmp_path, rows)

    # Diagnostic job directory must be preserved on failure.
    job_dirs = list(tmp_path.glob("feature_selection_cim_*"))
    assert len(job_dirs) == 1
