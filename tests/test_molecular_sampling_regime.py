"""Regression tests for CIM sampling_regime reporting in molecular_design tuning_solver."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MOL_DESIGN_DIR = REPO_ROOT / "example" / "molecular_design"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_tuning_modules(variant: str) -> tuple[types.ModuleType, types.ModuleType]:
    """Load cim_hardware and tuning_solver without triggering rdkit via optimization/__init__."""
    pkg_dir = MOL_DESIGN_DIR / variant / "qc_mol_design"
    opt_dir = pkg_dir / "optimization"
    module_specs = (
        ("qc_mol_design.config", pkg_dir / "config.py"),
        ("qc_mol_design.optimization.spin_encoding", opt_dir / "spin_encoding.py"),
        ("qc_mol_design.optimization.cim_hardware", opt_dir / "cim_hardware.py"),
        ("qc_mol_design.optimization.qubo", opt_dir / "qubo.py"),
        ("qc_mol_design.optimization.tuning_solver", opt_dir / "tuning_solver.py"),
    )
    touched = [
        "qc_mol_design",
        "qc_mol_design.optimization",
        *(name for name, _ in module_specs),
    ]
    saved = {name: sys.modules.get(name) for name in touched}
    try:
        root_pkg = types.ModuleType("qc_mol_design")
        root_pkg.__path__ = [str(pkg_dir)]
        sys.modules["qc_mol_design"] = root_pkg

        opt_pkg = types.ModuleType("qc_mol_design.optimization")
        opt_pkg.__path__ = [str(opt_dir)]
        sys.modules["qc_mol_design.optimization"] = opt_pkg

        loaded: dict[str, types.ModuleType] = {}
        for name, path in module_specs:
            loaded[name] = _load_module(name, path)
        return (
            loaded["qc_mol_design.optimization.cim_hardware"],
            loaded["qc_mol_design.optimization.tuning_solver"],
        )
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _run_cim_tuning(
    variant: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    repeats: int,
    max_batches: int,
    valid_sample=None,
) -> dict:
    cim_hardware, tuning_solver = _load_tuning_modules(variant)

    for var in (
        "QC_HISTORY_PREFIX_FILE",
        "QC_FIRST_BATCH_REUSE_DIR",
        "QC_EXPLORATION_REUSE_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("QC_QUBO_SOLVER", "kaiwu_cim")
    monkeypatch.setenv("QC_SOLVER_REPEATS", str(repeats))
    monkeypatch.setenv("QC_MAX_FEASIBILITY_BATCHES", str(max_batches))
    monkeypatch.setenv("QC_SPIN_ENCODING", "none")
    monkeypatch.setenv("KAIWU_CIM_TASK_CONTEXT", "qed_0_1_R00_0")
    monkeypatch.setenv("KAIWU_CIM_CACHE_DIR", str(tmp_path))

    fake_pool = [{0: 0, 1: 0} for _ in range(10)]

    def fake_solve_hardware(
        q_matrix,
        num_reads=10,
        prepared=None,
        context_override=None,
        return_metadata=False,
        **kwargs,
    ):
        del q_matrix, prepared, kwargs
        pool = list(fake_pool[:num_reads])
        meta = {
            "task_name": context_override,
            "used_cim": True,
            "cache_reused": False,
        }
        return (pool, meta) if return_metadata else pool

    monkeypatch.setattr(cim_hardware, "initialize_license", lambda: None)
    monkeypatch.setattr(cim_hardware, "solve_hardware", fake_solve_hardware)

    q_matrix = np.array([[-1.0, 0.5], [0.5, -1.0]])
    prepared = {
        "ising": np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.int64),
        "metadata": {},
    }
    samples = tuning_solver.solve_tuning(
        q_matrix,
        num_reads=10,
        cim_prepared=prepared,
        valid_sample=valid_sample,
    )
    assert len(samples) == cim_hardware.LAST_CALL["returned_reads"]
    return dict(cim_hardware.LAST_CALL)


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_single_call_regime_for_single_repeat_single_batch(
    variant: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """One repeat and one batch executes one CIM call and records single_call."""
    last_call = _run_cim_tuning(
        variant, monkeypatch, tmp_path, repeats=1, max_batches=1
    )
    assert last_call["hardware_calls"] == 1
    assert last_call["returned_reads"] == 10
    assert last_call["feasibility_batches"] == 1
    assert last_call["sampling_regime"] == "single_call"


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_single_call_regime_when_adaptive_batches_stop_early(
    variant: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """When batch 1 yields a valid sample, only one CIM call runs and regime is single_call."""
    last_call = _run_cim_tuning(
        variant,
        monkeypatch,
        tmp_path,
        repeats=1,
        max_batches=2,
        valid_sample=lambda _: True,
    )
    assert last_call["hardware_calls"] == 1
    assert last_call["returned_reads"] == 10
    assert last_call["feasibility_batches"] == 1
    assert last_call["sampling_regime"] == "single_call"


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_multi_call_regime_for_multiple_repeats(
    variant: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Multiple repeats execute multiple CIM calls and must record multi_call."""
    last_call = _run_cim_tuning(
        variant, monkeypatch, tmp_path, repeats=5, max_batches=1
    )
    assert last_call["hardware_calls"] == 5
    assert last_call["returned_reads"] == 50
    assert last_call["feasibility_batches"] == 1
    assert last_call["sampling_regime"] == "multi_call"


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_multi_call_regime_for_multiple_feasibility_batches(
    variant: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Fallback to a second feasibility batch executes 2 CIM calls and records multi_call."""
    last_call = _run_cim_tuning(
        variant,
        monkeypatch,
        tmp_path,
        repeats=1,
        max_batches=2,
        valid_sample=lambda _: False,
    )
    assert last_call["hardware_calls"] == 2
    assert last_call["returned_reads"] == 20
    assert last_call["feasibility_batches"] == 2
    assert last_call["sampling_regime"] == "multi_call"
