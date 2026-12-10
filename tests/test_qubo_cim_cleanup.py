"""CIM record cleanup must not delete pre-existing files in ``save_dir``."""

from types import SimpleNamespace

import numpy as np
import pytest

import kaiwu as kw
from kaiwu.torch_plugin.optimization import qubo


class _FakeExplorer:
    """Return a trivial split plan without touching the Kaiwu SDK."""

    def __init__(self, **_kwargs):
        pass

    def search(self, _matrix):
        return SimpleNamespace(
            split_matrix=np.eye(3), last_var_idx=np.array([0, 1, 2])
        )

    def restore_solution(self, _solution, vote=False):
        return np.array([1, 1, 1])


def _install_fake_cim(monkeypatch):
    """Replace CIM submission with one that writes a checkpoint record."""

    class FakeCIMOptimizer:
        def __init__(self, **_kwargs):
            pass

        def solve(self, _matrix):
            from pathlib import Path

            save_dir = Path(kw.common.CheckpointManager.save_dir)
            (save_dir / "generated_record.json").write_text("{}")
            record_dir = save_dir / "generated_task"
            record_dir.mkdir()
            (record_dir / "checkpoint.json").write_text("{}")
            return np.array([1, 1, 1])

    monkeypatch.setattr(qubo, "PrecisionSplitExplorer", _FakeExplorer)
    monkeypatch.setattr(kw.cim, "CIMOptimizer", FakeCIMOptimizer)
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", None)


def test_cleanup_preserves_preexisting_entries(monkeypatch, tmp_path):
    """Only records created by this solve are removed."""
    _install_fake_cim(monkeypatch)
    keep_file = tmp_path / "keep.txt"
    keep_file.write_text("important")
    keep_dir = tmp_path / "existing_task"
    keep_dir.mkdir()
    (keep_dir / "checkpoint.json").write_text("keep")

    result = qubo._solve_ising_kaiwu_cim(
        np.eye(3), save_dir=tmp_path, cleanup_records=True
    )

    assert result.tolist() == [[1, 1, 1]]
    assert keep_file.read_text() == "important"
    assert (keep_dir / "checkpoint.json").read_text() == "keep"
    assert not (tmp_path / "generated_record.json").exists()
    assert not (tmp_path / "generated_task").exists()


def test_cleanup_disabled_keeps_generated_records(monkeypatch, tmp_path):
    """cleanup_records=False leaves generated records in place."""
    _install_fake_cim(monkeypatch)

    qubo._solve_ising_kaiwu_cim(
        np.eye(3), save_dir=tmp_path, cleanup_records=False
    )

    assert (tmp_path / "generated_record.json").exists()
    assert (tmp_path / "generated_task" / "checkpoint.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
