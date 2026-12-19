"""Check the strict CLI's sampling budget without an SDK license or external data."""

import csv
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch


SOURCE = Path(__file__).resolve().parents[1] / "example/rbm_molecular_design/cim_sa"


@dataclass
class Reference:
    reference_id: str = "R00"
    smiles: str = "CC"
    test_position: int = 0
    size_stratum: str = "small"
    n_heavy_atoms: int = 2
    n_qubo_vars: int = 1


def design(*, exploration_bitstrings, **_):
    """One replay or three returned candidates, followed by a two-candidate pool."""
    selected, audit = [], []
    for step, reads in enumerate((0 if exploration_bitstrings else 3, 2)):
        for rank in range(max(1, reads)):
            row = {"step": step, "sample_rank": rank, "solver_returned_reads": reads,
                   "valid": False}
            audit.append(row)
            if rank == 0:
                selected.append(row)
    return SimpleNamespace(samples_raw=selected, solver_reads=audit, trajectory=[], samples_unique=[])


def load_module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, SOURCE / path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(monkeypatch):
    # Isolate the example from the separate SQA package with the same import name.
    def stub(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for key in ("QC_SOLVER_REPEATS", "QC_SPIN_ENCODING", "QC_MAX_FEASIBILITY_BATCHES"):
        monkeypatch.delenv(key, raising=False)
    stub("qc_mol_design")
    config = load_module(monkeypatch, "qc_mol_design.config", "qc_mol_design/config.py")
    stub("qc_mol_design.data", load_zinc12k=Mock(), split_dataset=Mock(
        return_value=(pd.DataFrame({"smiles": []}), None, None)),
        load_reference_manifest=Mock(return_value=[Reference()]),
        select_references=lambda refs, ids: refs, manifest_sha256=Mock(return_value="test"))
    model = Mock()
    stub("qc_mol_design.models", build_fingerprint_model=model, CRBM=model)
    monkeypatch.setattr(torch, "load", Mock(return_value={
        "format_version": 3, "feature_schema": config.ATOM_FEATURE_SCHEMA, "gcn": {}, "crbm": {},
    }))
    stub("qc_mol_design.optimization", MolecularDesigner=Mock(return_value=SimpleNamespace(design=design)))
    stub("qc_mol_design.optimization.designer", _count_rings=Mock())
    stub("qc_mol_design.evaluation", generation_quality_metrics=Mock(return_value={}),
         summarise_generation=Mock(return_value={
             "n_sampled": 2, "n_valid": 0, "n_in_range": 0, "success_all_pct": 0,
         }))
    module = load_module(monkeypatch, "cim_sa_entry", "run_generation_strict.py")
    monkeypatch.setattr(module, "set_seed", Mock())
    return module


@pytest.mark.parametrize("option,value", [
    ("--reads", "0"), ("--reads", "-1"), ("--sweeps", "0"), ("--sweeps", "-1"),
])
def test_invalid_fixed_sa_budget_stops_before_loading_data(cli, tmp_path, monkeypatch, option, value):
    output = tmp_path / "output"
    config = sys.modules["qc_mol_design.config"].CFG
    original = (config.sa_reads, config.sa_sweeps)
    monkeypatch.setenv("QC_QUBO_SOLVER", "neal")
    monkeypatch.setattr(sys, "argv", [
        "run_generation_strict.py", "--solver", "kaiwu", "--save-dir", str(output), option, value,
    ])
    with pytest.raises(ValueError, match=option):
        cli.main()
    assert (config.sa_reads, config.sa_sweeps) == original
    assert os.environ["QC_QUBO_SOLVER"] == "neal"
    sys.modules["qc_mol_design.data"].load_zinc12k.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("key,value", [
    ("QC_SOLVER_REPEATS", "3"), ("QC_SPIN_ENCODING", "gauge"), ("QC_MAX_FEASIBILITY_BATCHES", "2"),
])
def test_replay_cannot_bypass_fixed_sa_options(cli, tmp_path, monkeypatch, key, value):
    output = tmp_path / "output"
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({"qed:0:R00": ["0"]}), encoding="utf-8")
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", [
        "run_generation_strict.py", "--solver", "kaiwu", "--save-dir", str(output),
        "--bands", "0", "--exploration-file", str(replay), "--n-explore", "1", "--n-optimize", "0",
    ])
    with pytest.raises(ValueError, match="cim_precision"):
        cli.main()
    sys.modules["qc_mol_design.data"].load_zinc12k.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("options,reads,sweeps,matched", [
    ([], 100, 10000, False),
    (["--reads", "7", "--sweeps", "321"], 7, 321, False),
    (["--lambda-mode", "cim_precision", "--reads", "10"], 10, 10000, True),
], ids=["default", "custom-budget", "matched"])
def test_cli_counts_each_returned_pool_once(cli, tmp_path, monkeypatch, options, reads, sweeps, matched):
    if matched:
        monkeypatch.setenv("QC_SPIN_ENCODING", "gauge")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"test")
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({"qed:0:R00": ["0"]}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "run_generation_strict.py", "--solver", "kaiwu", "--checkpoint", str(checkpoint),
        "--save-dir", str(tmp_path), "--bands", "0,1", "--exploration-file", str(replay),
        "--n-explore", "1", "--n-optimize", "1", *options,
    ])
    cli.main()

    meta = json.loads((tmp_path / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["params"]["reads"] == reads
    assert meta["params"]["sweeps"] == sweeps
    assert meta["params"]["spin_encoding"] == ("gauge" if matched else "none")
    assert meta["params"]["both_solvers_use_14bit_integer_matrix"] is matched
    assert meta["tuning_protocol"] == ("matched_integer_inputs_validity_selection_v1" if matched else None)
    assert meta["counts"]["raw"] == 4
    with (tmp_path / "solver_reads.csv").open(encoding="utf-8") as handle:
        audit = list(csv.DictReader(handle))
    assert [int(row["solver_returned_reads"]) for row in audit] == [0, 2, 2, 3, 3, 3, 2, 2]
    # The matched protocol retains its original audit-row count.
    assert [row["solver_reads"] for row in meta["conditions"]] == ([3, 5] if matched else [2, 5])
    assert meta["counts"]["solver_reads"] == (8 if matched else 7)
