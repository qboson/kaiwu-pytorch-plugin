"""Offline regressions for molecular generation's fixed-lambda SA dispatch."""

import importlib.util
import os
from pathlib import Path
import sys
import types
from unittest import mock

import pytest


@pytest.fixture
def solver():
    """Load the real solver with unrelated scientific and SDK imports isolated."""
    names = (
        "numpy", "torch", "qc_mol_design",
        "qc_mol_design.optimization", "qc_mol_design.optimization.cim_hardware",
        "qc_mol_design.optimization.qubo", "qc_mol_design.optimization.spin_encoding",
    )
    modules = {name: types.ModuleType(name) for name in names}
    for module in modules.values():
        module.__path__ = []
    qubo = modules["qc_mol_design.optimization.qubo"]
    qubo.solve_qubo = mock.Mock(return_value=[{"result": 1}])
    qubo._decode_cim_pool = mock.Mock()
    spin = modules["qc_mol_design.optimization.spin_encoding"]
    spin.encode_prepared = mock.Mock(return_value={"encoded": True})
    spin.physical_matrix = mock.Mock()
    path = Path(__file__).resolve().parents[1] / "cim_sa/qc_mol_design/optimization/tuning_solver.py"
    spec = importlib.util.spec_from_file_location("qc_mol_design.optimization.tuning_solver", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, modules):
        config = importlib.util.spec_from_file_location("qc_mol_design.config", path.parents[1] / "config.py")
        sys.modules[config.name] = importlib.util.module_from_spec(config)
        config.loader.exec_module(sys.modules[config.name])
        spec.loader.exec_module(module)
    with mock.patch.dict(os.environ, {"QC_QUBO_SOLVER": "kaiwu"}, clear=True):
        yield module, qubo, spin


@pytest.mark.parametrize("reads,sweeps", [(0, 1), (-1, 1), (1, 0), (1, -1)])
def test_fixed_sa_rejects_nonpositive_budgets_before_dispatch(solver, reads, sweeps):
    module, qubo, _ = solver
    with pytest.raises(ValueError, match="positive"):
        module.solve_tuning(object(), reads, sweeps)
    qubo.solve_qubo.assert_not_called()


@pytest.mark.parametrize("reads", [1, 10, 100])
def test_fixed_lambda_dispatches_to_sa_with_requested_budget(solver, reads):
    module, qubo, _ = solver
    matrix = object()
    initial = [{0: 1}]
    result = module.solve_tuning(matrix, reads, 123, initial_states=initial)
    assert result == [{"result": 1}]
    qubo.solve_qubo.assert_called_once_with(matrix, reads, 123, initial_states=initial)


@pytest.mark.parametrize("key,value", [
    ("QC_SOLVER_REPEATS", "3"),
    ("QC_SPIN_ENCODING", "gauge"),
    ("QC_MAX_FEASIBILITY_BATCHES", "2"),
])
def test_fixed_lambda_rejects_tuning_options_instead_of_ignoring_them(solver, key, value):
    module, qubo, _ = solver
    with mock.patch.dict(os.environ, {key: value}):
        with pytest.raises(ValueError, match="cim_precision"):
            module.solve_tuning(object(), 100)
    qubo.solve_qubo.assert_not_called()


def test_prepared_sa_keeps_matched_repeats_and_restores_seed(solver):
    module, qubo, spin = solver
    matrix, prepared = object(), object()
    qubo.solve_qubo.return_value = [{"sample": i} for i in range(10)]
    with mock.patch.dict(os.environ, {"QC_SOLVER_REPEATS": "3", "QC_SPIN_ENCODING": "gauge"}):
        result = module.solve_tuning(matrix, 10, 123, cim_prepared=prepared)
    assert len(result) == 30
    assert spin.encode_prepared.call_args_list == [
        mock.call(prepared, "gauge", 42),
        mock.call(prepared, "gauge", 100042),
        mock.call(prepared, "gauge", 200042),
    ]
    assert module.CFG.seed == 42
    assert qubo.solve_qubo.call_count == 3


def test_prepared_sa_still_requires_ten_reads(solver):
    module, qubo, _ = solver
    with pytest.raises(ValueError, match="10 reads"):
        module.solve_tuning(object(), 100, cim_prepared=object())
    qubo.solve_qubo.assert_not_called()


def test_prepared_sa_restores_seed_when_solver_fails(solver):
    module, qubo, _ = solver
    qubo.solve_qubo.side_effect = RuntimeError("solver failed")
    with mock.patch.dict(os.environ, {"QC_SOLVER_REPEATS": "3"}):
        with pytest.raises(RuntimeError, match="solver failed"):
            module.solve_tuning(object(), 10, cim_prepared=object())
    assert module.CFG.seed == 42


def test_cim_still_requires_prepared_data(solver):
    module, qubo, _ = solver
    with mock.patch.dict(os.environ, {"QC_QUBO_SOLVER": "kaiwu_cim"}):
        with pytest.raises(ValueError, match="same integer encoding"):
            module.solve_tuning(object(), 10)
    qubo.solve_qubo.assert_not_called()


@pytest.mark.parametrize("forced", [False, True], ids=["solver", "forced"])
def test_design_records_actual_sa_calls_and_forced_input(forced):
    """Run both fixed-SA paths through design with an isolated solver backend."""
    import subprocess

    for dependency in ("numpy", "torch", "rdkit", "sklearn", "kaiwu"):
        pytest.importorskip(dependency)
    root = Path(__file__).resolve().parents[3]
    case = Path(__file__).resolve().parents[1] / "cim_sa"
    script = '''
import os
import sys
from unittest import mock
import pytest
from qc_mol_design.config import CFG
from qc_mol_design.optimization.designer import MolecularDesigner
from qc_mol_design.optimization.qubo import MoleculeQUBO
from qc_mol_design.optimization import tuning_solver

class Model:
    def to(self, device): return self
    def eval(self): return self

model = MolecularDesigner(Model(), Model())
num_vars = MoleculeQUBO(["C", "C"], [4, 4]).n_vars
backend = mock.Mock(side_effect=lambda Q, *args, **kwargs: [{i: 0 for i in range(Q.shape[0])}])
with mock.patch.dict(os.environ, {"QC_QUBO_SOLVER": "kaiwu"}, clear=True), \\
     mock.patch.object(tuning_solver, "solve_qubo", backend), mock.patch.object(CFG, "lambda_mode", "fixed"):
    forced = sys.argv[1] == "forced"
    if forced:
        replay = dict(n_explore=1, n_optimize=0, exploration_bitstrings=["0" * num_vars])
        with pytest.raises(ValueError, match="--reads"):
            model.design("CC", sa_reads=0, **replay)
        with mock.patch.dict(os.environ, {"QC_SPIN_ENCODING": "gauge"}):
            with pytest.raises(ValueError, match="cim_precision"):
                model.design("CC", **replay)
        backend.assert_not_called()
    result = model.design("CC", n_explore=1, n_optimize=0, sa_reads=100,
                          exploration_bitstrings=["0" * num_vars] if forced else None)
    assert len(result.solver_reads) == 1
    assert result.solver_reads[0]["solver_returned_reads"] == (0 if forced else 1)
    assert result.solver_reads[0]["feasibility_batches"] == (0 if forced else 1)
    assert backend.call_count == (0 if forced else 1)
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(case)))
    completed = subprocess.run([sys.executable, "-c", script, "forced" if forced else "solver"], env=env, text=True,
                               capture_output=True, timeout=120, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
