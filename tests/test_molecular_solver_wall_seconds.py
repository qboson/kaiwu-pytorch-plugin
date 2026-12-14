"""Regression tests verifying solver_wall_seconds includes invalid steps."""

import csv
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import types

import pandas as pd
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class _FakeReference:
    reference_id: str = "R00"
    smiles: str = "CCO"
    n_heavy_atoms: int = 3
    n_qubo_vars: int = 6
    test_position: int = 0
    size_stratum: str = "small"


@dataclass
class _FakeDesignResult:
    samples_raw: list
    trajectory: list
    samples_unique: list
    solver_reads: list


def _load_strict_runner(variant: str):
    path = _ROOT / "example" / "molecular_design" / variant / "run_generation_strict.py"
    spec = importlib.util.spec_from_file_location(
        f"_test_run_generation_strict_{variant}", path
    )
    module = importlib.util.module_from_spec(spec)
    saved_sys_path = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_sys_path
    return module


def _run_strict_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    samples_raw: list,
    trajectory: list,
    solver_reads: list,
) -> dict:
    ckpt_path = tmp_path / "checkpoint.pt"
    torch.save(
        {"format_version": 3, "feature_schema": "v3", "gcn": {}, "crbm": {}},
        ckpt_path,
    )
    manifest_path = tmp_path / "references.json"
    manifest_path.write_text("{}", encoding="utf-8")
    budget_path = tmp_path / "budget.json"
    budget_path.write_text("{}", encoding="utf-8")
    save_dir = tmp_path / "out"

    pkg = types.ModuleType("qc_mol_design")
    cfg_mod = types.ModuleType("qc_mol_design.config")

    class _Cfg:
        seed = 0
        device = "cpu"
        data_path = ""
        target_prop = "qed"
        target_range = (0.5, 0.6)
        qubo_mode = "strict"
        lambda_mode = "fixed"
        cim_penalty_ratio = 4.0
        sa_sweeps = 10
        sa_reads = 5
        n_explore = 1
        n_optimize = 2
        valency_penalty = 1.0
        penalty_scale = 1.0

    cfg_mod.CFG = _Cfg
    cfg_mod.ATOM_FEATURE_SCHEMA = "v3"

    data_mod = types.ModuleType("qc_mol_design.data")
    df = pd.DataFrame({"smiles": ["CCO"]})
    data_mod.load_zinc12k = lambda: df
    data_mod.split_dataset = lambda data, seed=0: (data, data, data)
    data_mod.load_reference_manifest = (
        lambda path, test_df=None, expected_count=25: [_FakeReference()]
    )
    data_mod.select_references = lambda refs, req: refs
    data_mod.manifest_sha256 = lambda path: "fake_manifest_sha"

    models_mod = types.ModuleType("qc_mol_design.models")

    class _DummyNet:
        def to(self, _device):
            return self

        def load_state_dict(self, _state):
            pass

        def eval(self):
            pass

    models_mod.build_fingerprint_model = _DummyNet
    models_mod.CRBM = _DummyNet

    opt_mod = types.ModuleType("qc_mol_design.optimization")
    des_mod = types.ModuleType("qc_mol_design.optimization.designer")
    des_mod._count_rings = lambda _smiles: 0

    class _FakeDesigner:
        def __init__(self, _gcn, _crbm):
            pass

        def design(self, **_kwargs):
            unique = [dict(row) for row in samples_raw if row.get("valid")]
            return _FakeDesignResult(
                samples_raw=[dict(row) for row in samples_raw],
                trajectory=[dict(row) for row in trajectory],
                samples_unique=unique,
                solver_reads=[dict(row) for row in solver_reads],
            )

    opt_mod.MolecularDesigner = _FakeDesigner

    eval_mod = types.ModuleType("qc_mol_design.evaluation")
    eval_mod.summarise_generation = lambda rows, _prop, _tr, _train: {
        "n_sampled": len(rows),
        "n_valid": sum(bool(r.get("valid")) for r in rows),
        "n_in_range": sum(bool(r.get("valid")) for r in rows),
        "success_all_pct": 0.0,
    }
    eval_mod.generation_quality_metrics = lambda _rows, _train: {}

    injected = {
        "qc_mol_design": pkg,
        "qc_mol_design.config": cfg_mod,
        "qc_mol_design.data": data_mod,
        "qc_mol_design.models": models_mod,
        "qc_mol_design.optimization": opt_mod,
        "qc_mol_design.optimization.designer": des_mod,
        "qc_mol_design.evaluation": eval_mod,
    }
    for name, mod in injected.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setenv("QC_SQA_BUDGET_FILE", str(budget_path))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_generation_strict.py",
            "--save-dir",
            str(save_dir),
            "--checkpoint",
            str(ckpt_path),
            "--reference-manifest",
            str(manifest_path),
            "--bands",
            "0",
            "--solver",
            "sqa",
        ],
    )

    runner = _load_strict_runner(variant)
    runner.main()

    with (save_dir / "reference_success_rates.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_solver_wall_seconds_includes_invalid_steps_and_avoids_read_double_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    samples_raw = [
        {"valid": False, "solve_seconds": 1.25, "smiles": ""},
        {"valid": True, "solve_seconds": 0.50, "smiles": "CCO"},
        {"valid": False, "solve_seconds": 2.00, "smiles": ""},
    ]
    trajectory = [
        {
            **samples_raw[1],
            "best_free_energy": -1.0,
            "auc_best_free_energy_normalized_time": -1.0,
            "auc_normalized_best_fe_regret": 0.0,
        }
    ]
    # Multiple reads per step repeat the step's solve_seconds; total wall time
    # must sum over samples_raw (one entry per step), not solver_reads.
    solver_reads = [
        dict(samples_raw[0]),
        dict(samples_raw[0]),
        dict(samples_raw[0]),
        dict(samples_raw[1]),
        dict(samples_raw[1]),
        dict(samples_raw[2]),
        dict(samples_raw[2]),
    ]

    row = _run_strict_main(
        tmp_path, monkeypatch, variant, samples_raw, trajectory, solver_reads
    )
    assert float(row["solver_wall_seconds"]) == pytest.approx(3.75)


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_solver_wall_seconds_nonzero_when_all_steps_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    samples_raw = [
        {"valid": False, "solve_seconds": 1.25, "smiles": ""},
        {"valid": False, "solve_seconds": 2.00, "smiles": ""},
    ]
    row = _run_strict_main(
        tmp_path, monkeypatch, variant, samples_raw, trajectory=[], solver_reads=samples_raw
    )
    assert float(row["solver_wall_seconds"]) == pytest.approx(3.25)


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_compute_solver_wall_seconds_helper(variant: str) -> None:
    runner = _load_strict_runner(variant)
    assert runner.compute_solver_wall_seconds([]) == 0.0
    assert runner.compute_solver_wall_seconds(
        [{"solve_seconds": 0.4}, {"solve_seconds": 1.6}]
    ) == pytest.approx(2.0)
