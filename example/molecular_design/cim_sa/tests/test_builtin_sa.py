"""Regression checks for floating-point state flips in the SA fallback."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

MOL_DESIGN_DIR = Path(__file__).resolve().parents[2]


def _pop_qc_mol_design_modules():
    removed = {}
    for name in list(sys.modules):
        if name == "qc_mol_design" or name.startswith("qc_mol_design."):
            removed[name] = sys.modules.pop(name)
    return removed


@pytest.fixture(params=["cim_sa", "sqa"])
def qubo(request, monkeypatch):
    variant_dir = str(MOL_DESIGN_DIR / request.param)
    saved = _pop_qc_mol_design_modules()
    monkeypatch.syspath_prepend(variant_dir)
    try:
        yield importlib.import_module("qc_mol_design.optimization.qubo")
    finally:
        _pop_qc_mol_design_modules()
        sys.modules.update(saved)


@pytest.mark.parametrize("initial_states", [None, [{0: 0, 1: 1}]])
def test_builtin_sa_flips_float_states(qubo, monkeypatch, initial_states):
    # Zero energy makes every proposed flip accepted. Control the random
    # start and selected bit so the final state proves the flip happened.
    monkeypatch.setattr(qubo.np.random, "randint", lambda *args: np.array([0, 1]))
    monkeypatch.setattr(qubo.random, "randint", lambda *args: 0)

    solutions = qubo._solve_builtin_sa(
        np.zeros((2, 2)), num_reads=2, num_sweeps=1,
        initial_states=initial_states,
    )

    assert solutions == [{0: 1, 1: 1}, {0: 1, 1: 1}]


def test_builtin_sa_restores_rejected_flip(qubo, monkeypatch):
    # Starting from the optimum, an uphill move is always rejected when
    # the uniform draw is one. The original float state must be restored.
    monkeypatch.setattr(qubo.random, "random", lambda: 1.0)

    solutions = qubo._solve_builtin_sa(
        np.array([[2.5]]), num_reads=2, num_sweeps=3,
        initial_states=[{0: 0}],
    )

    assert solutions == [{0: 0}, {0: 0}]


def test_public_solver_falls_back_and_sorts_by_energy(qubo, monkeypatch):
    def unavailable(*args, **kwargs):
        raise ImportError("optional sampler is not installed")

    monkeypatch.delenv("QC_QUBO_SOLVER", raising=False)
    monkeypatch.setattr(qubo, "_solve_sqa", unavailable)
    monkeypatch.setattr(qubo, "_solve_neal", unavailable)
    monkeypatch.setattr(qubo.random, "random", lambda: 1.0)
    flips = iter([0, 1])
    monkeypatch.setattr(qubo.random, "randint", lambda *args: next(flips))
    Q = np.array([[-1.25, 0.5], [0.0, -3.5]])

    solutions = qubo.solve_qubo(
        Q, num_reads=2, num_sweeps=1, initial_states=[{0: 0, 1: 0}],
    )

    assert solutions == [{0: 0, 1: 1}, {0: 1, 1: 0}]
    energies = [np.array(list(s.values())) @ Q @ np.array(list(s.values()))
                for s in solutions]
    assert energies == [-3.5, -1.25]
