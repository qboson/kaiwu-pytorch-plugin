"""Fixed-lambda dispatch and matched sampling contracts, without SDK/hardware calls."""
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


SOURCE = Path(__file__).resolve().parents[1] / "example/molecular_design/cim_sa"


def load_module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def solver(monkeypatch):
    # Load the real example modules without importing the unrelated RDKit/GCN
    # exports in optimization/__init__.py or colliding with the SQA example.
    for name, path in (
        ("qc_mol_design", SOURCE / "qc_mol_design"),
        ("qc_mol_design.optimization", SOURCE / "qc_mol_design/optimization"),
    ):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, package)
    for name in ("config", "optimization.spin_encoding", "optimization.qubo",
                 "optimization.cim_hardware", "optimization.tuning_solver"):
        module = load_module(monkeypatch, "qc_mol_design." + name,
                             SOURCE / "qc_mol_design" / (name.replace(".", "/") + ".py"))
    for name in ("QC_SOLVER_REPEATS", "QC_SPIN_ENCODING", "QC_MAX_FEASIBILITY_BATCHES",
                 "QC_HISTORY_PREFIX_FILE", "QC_FIRST_BATCH_REUSE_DIR", "QC_EXPLORATION_REUSE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("QC_QUBO_SOLVER", "kaiwu")
    return module


@pytest.mark.parametrize("reads", [100, 10, 7])
def test_fixed_lambda_reaches_standard_kaiwu_backend(solver, monkeypatch, reads):
    qubo = sys.modules["qc_mol_design.optimization.qubo"]
    Q = np.array([[-1.0, 0.5], [0.0, -2.0]])
    initial = [{0: 1, 1: 0}]
    # An ordinary backend pool need not fill the requested size_limit.
    pool = [{0: 1, 1: 1}]
    backend = Mock(return_value=pool)
    monkeypatch.setattr(qubo, "_solve_kaiwu", backend)
    seed = solver.CFG.seed

    result = solver.solve_tuning(Q, reads, 123, initial_states=initial)

    assert result is pool
    backend.assert_called_once_with(Q, reads, 123, initial, prepared=None)
    assert solver.CFG.seed == seed


@pytest.mark.parametrize("name,value", [
    ("QC_SOLVER_REPEATS", "0"), ("QC_SOLVER_REPEATS", "2"),
    ("QC_SOLVER_REPEATS", "3"), ("QC_SOLVER_REPEATS", "5"),
    ("QC_SPIN_ENCODING", "gauge"), ("QC_SPIN_ENCODING", "permute"),
    ("QC_SPIN_ENCODING", "gauge_permute"), ("QC_SPIN_ENCODING", "invalid"),
    ("QC_MAX_FEASIBILITY_BATCHES", "0"), ("QC_MAX_FEASIBILITY_BATCHES", "2"),
    ("QC_MAX_FEASIBILITY_BATCHES", "4"),
])
def test_fixed_lambda_rejects_unprepared_matched_options(solver, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    backend = Mock()
    monkeypatch.setattr(solver, "solve_qubo", backend)
    with pytest.raises(ValueError, match="Matched-sampling options require cim_precision"):
        solver.solve_tuning(np.eye(2), 100, valid_sample=lambda sample: True)
    backend.assert_not_called()


@pytest.mark.parametrize("prepared", [False, True])
def test_backend_errors_propagate_and_seed_is_restored(solver, monkeypatch, prepared):
    seed = solver.CFG.seed
    failure = RuntimeError("backend failed")
    monkeypatch.setattr(solver, "solve_qubo", Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as error:
        solver.solve_tuning(np.eye(2), cim_prepared=(
            {"ising": np.eye(3), "metadata": {}} if prepared else None))
    assert error.value is failure
    assert solver.CFG.seed == seed


def test_prepared_sa_keeps_encoding_repeat_and_adaptive_budgets(solver, monkeypatch):
    monkeypatch.setenv("QC_SOLVER_REPEATS", "3")
    monkeypatch.setenv("QC_SPIN_ENCODING", "gauge_permute")
    monkeypatch.setenv("QC_MAX_FEASIBILITY_BATCHES", "3")
    prepared = {"ising": np.eye(3, dtype=int), "metadata": {}}
    Q, initial = np.eye(2), [{0: 0, 1: 1}]
    seed = solver.CFG.seed
    seeds = []

    def backend(matrix, reads, sweeps, initial_states, cim_prepared):
        assert matrix is Q and initial_states is initial
        assert (reads, sweeps) == (10, 321)
        assert cim_prepared["metadata"]["spin_encoding"] == "gauge_permute"
        assert cim_prepared["metadata"]["spin_encoding_seed"] == solver.CFG.seed
        assert cim_prepared["ising"] is prepared["ising"]
        seeds.append(solver.CFG.seed)
        return [{0: int(len(seeds) > 3), 1: 1}] * reads

    monkeypatch.setattr(solver, "solve_qubo", backend)
    samples = solver.solve_tuning(Q, 10, 321, initial, prepared,
                                  valid_sample=lambda sample: sample[0] == 1)
    assert len(samples) == 60
    assert seeds == [seed + batch * 1000000 + repeat * 100000
                     for batch in range(2) for repeat in range(3)]
    assert solver.CFG.seed == seed
    assert prepared["metadata"] == {}


def test_prepared_sa_rejects_short_pool(solver, monkeypatch):
    seed = solver.CFG.seed
    monkeypatch.setattr(solver, "solve_qubo", Mock(return_value=[{0: 1}]))
    with pytest.raises(RuntimeError, match="SA candidate budget mismatch"):
        solver.solve_tuning(np.eye(1), cim_prepared={"ising": np.eye(2), "metadata": {}})
    assert solver.CFG.seed == seed


@pytest.mark.parametrize("backend,reads,prepared", [
    ("kaiwu_cim", 10, None), ("kaiwu_cim", 100, {"ising": np.eye(2), "metadata": {}}),
    ("kaiwu", 100, {"ising": np.eye(2), "metadata": {}}),
])
def test_matched_guard_still_requires_preparation_and_ten_reads(
        solver, monkeypatch, backend, reads, prepared):
    monkeypatch.setenv("QC_QUBO_SOLVER", backend)
    with pytest.raises(ValueError, match="Both arms require 10 reads"):
        solver.solve_tuning(np.eye(1), reads, cim_prepared=prepared)


def test_prepared_cim_keeps_budget_and_actual_call_metadata(solver, monkeypatch, tmp_path):
    monkeypatch.setenv("QC_QUBO_SOLVER", "kaiwu_cim")
    monkeypatch.setenv("QC_SOLVER_REPEATS", "3")
    monkeypatch.setenv("QC_MAX_FEASIBILITY_BATCHES", "3")
    monkeypatch.setenv("KAIWU_CIM_TASK_CONTEXT", "condition_0")
    monkeypatch.setenv("KAIWU_CIM_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(solver.cim_hardware, "initialize_license", Mock())

    def hardware(Q, num_reads, prepared, context_override, return_metadata):
        assert num_reads == 10 and return_metadata
        valid = "_batch1_" in context_override
        return [{0: int(valid)}] * 10, {
            "task_name": context_override, "cache_reused": False, "used_cim": True}

    monkeypatch.setattr(solver.cim_hardware, "solve_hardware", hardware)
    # Restore LAST_CALL even though solve_tuning replaces the dictionary.
    monkeypatch.setattr(solver.cim_hardware, "LAST_CALL", {})
    result = solver.solve_tuning(np.eye(1), cim_prepared={"ising": np.eye(2), "metadata": {}},
                                 valid_sample=lambda sample: sample[0] == 1)
    meta = solver.cim_hardware.LAST_CALL
    assert len(result) == meta["returned_reads"] == 60
    assert meta["hardware_calls"] == 6
    assert meta["solver_repeats"] == 3
    assert meta["feasibility_batches"] == 2
    assert len(json.loads((tmp_path / "step_calls.jsonl").read_text())["calls"]) == 6


@pytest.mark.parametrize("reads,returned", [(100, 7), (10, 10)])
def test_design_records_actual_ordinary_sa_pool(solver, monkeypatch, reads, returned):
    dependencies = {
        "qc_mol_design.data.featurizer": {
            "graph_from_atoms_adj": Mock(),
            "mol_to_graph": lambda smiles: (np.ones((2, 9)), np.eye(2), np.ones(2)),
        },
        "qc_mol_design.data.loader": {"discretize": lambda values, prop: [0]},
        "qc_mol_design.models.crbm": {"CRBM": object},
        "qc_mol_design.models.graph_conv": {"NeuralFingerprint": object},
        "sklearn.linear_model": {"LinearRegression": Mock},
    }
    atom = SimpleNamespace(GetSymbol=lambda: "C", GetFormalCharge=lambda: 0)
    dependencies["rdkit"] = {"Chem": SimpleNamespace(
        MolFromSmiles=lambda smiles: SimpleNamespace(GetAtoms=lambda: [atom, atom]))}
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    designer = load_module(monkeypatch, "qc_mol_design.optimization.designer",
                           SOURCE / "qc_mol_design/optimization/designer.py")
    monkeypatch.setattr(designer, "adj_to_smiles", lambda *args, **kwargs: "CC")
    monkeypatch.setattr(designer, "compute_rdkit_props", lambda smiles: None)
    backend = Mock(return_value=[{0: 1}] * returned)
    monkeypatch.setattr(sys.modules["qc_mol_design.optimization.qubo"], "_solve_kaiwu", backend)
    result = designer.MolecularDesigner(Mock(), Mock()).design(
        "CC", n_explore=1, n_optimize=0, sa_reads=reads, sa_sweeps=123)
    assert len(result.solver_reads) == returned
    assert len(result.samples_raw) == 1
    assert result.samples_raw[0]["solver_returned_reads"] == returned
    assert result.samples_raw[0]["solver_repeats"] == 1
    assert result.samples_raw[0]["feasibility_batches"] == 1
    backend.assert_called_once()
    assert backend.call_args.args[1:3] == (reads, 123)


@pytest.mark.parametrize("lambda_mode", ["fixed", "cim_precision"])
def test_run_metadata_reports_selected_protocol(solver, monkeypatch, tmp_path, lambda_mode):
    monkeypatch.syspath_prepend(str(SOURCE))
    runner = load_module(monkeypatch, "_cim_sa_generation_test", SOURCE / "run_generation_strict.py")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixture checkpoint")
    monkeypatch.setattr(torch, "load", Mock(return_value={
        "format_version": 3, "feature_schema": sys.modules["qc_mol_design.config"].ATOM_FEATURE_SCHEMA,
        "gcn": {}, "crbm": {},
    }))
    monkeypatch.setattr(sys, "argv", [str(SOURCE / "run_generation_strict.py"),
        "--solver", "kaiwu", "--save-dir", str(tmp_path), "--checkpoint", str(checkpoint),
        "--lambda-mode", lambda_mode, "--bands", "0"])

    @dataclass
    class Reference:
        reference_id: str = "R00"
        smiles: str = "CC"
        test_position: int = 0
        size_stratum: str = "small"
        n_heavy_atoms: int = 2
        n_qubo_vars: int = 1

    # Only dataset/model/evaluation boundaries are replaced. Run the real main
    # and flush to inspect the JSON actually written, with real NumPy/PyTorch.
    data = ModuleType("qc_mol_design.data")
    data.load_zinc12k = lambda: None
    data.split_dataset = lambda *args, **kwargs: ({"smiles": np.array(["CC"])}, None, None)
    data.load_reference_manifest = lambda *args, **kwargs: [Reference()]
    data.select_references = lambda refs, ids: refs
    data.manifest_sha256 = lambda path: "fixture-manifest"
    models = ModuleType("qc_mol_design.models")
    models.build_fingerprint_model = Mock
    models.CRBM = Mock
    evaluation = ModuleType("qc_mol_design.evaluation")
    evaluation.summarise_generation = lambda *args: {
        "n_sampled": 0, "n_valid": 0, "n_in_range": 0, "success_all_pct": 0.0}
    evaluation.generation_quality_metrics = lambda *args: {}
    designer = ModuleType("qc_mol_design.optimization.designer")
    designer._count_rings = lambda smiles: 0
    for module in (data, models, evaluation, designer):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    result = SimpleNamespace(samples_raw=[], trajectory=[], samples_unique=[],
                             solver_reads=[{"sample": 1}] * 7)
    monkeypatch.setattr(sys.modules["qc_mol_design.optimization"], "MolecularDesigner",
                        Mock(return_value=SimpleNamespace(design=Mock(return_value=result))), raising=False)

    runner.main()

    meta = json.loads((tmp_path / "run_meta.json").read_text())
    matched = lambda_mode == "cim_precision"
    assert meta["tuning_protocol"] == (
        "matched_integer_inputs_validity_selection_v1" if matched else None)
    assert meta["params"]["both_solvers_use_14bit_integer_matrix"] is matched
    assert meta["hardware_adapted_objective"] is matched
    assert meta["params"]["reads"] == 100
    assert meta["counts"]["solver_reads"] == 7
    assert meta["conditions"][0]["solver_reads"] == 7
