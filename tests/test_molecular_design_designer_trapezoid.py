"""Regression tests for NumPy 2.x trajectory AUC integration in MolecularDesigner."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("cim_sa", "sqa")


@contextmanager
def _load_designer_module(variant: str):
    """Import qc_mol_design.optimization.designer for one variant and restore state."""
    variant_root = str(REPO_ROOT / "example" / "molecular_design" / variant)
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    for name in list(saved_modules):
        sys.modules.pop(name, None)

    sys.path.insert(0, variant_root)
    try:
        designer_mod = importlib.import_module("qc_mol_design.optimization.designer")
        yield designer_mod
    finally:
        if variant_root in sys.path:
            sys.path.remove(variant_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


class _DummyAtom:
    def __init__(self, symbol: str, charge: int = 0) -> None:
        self._symbol = symbol
        self._charge = charge

    def GetSymbol(self) -> str:
        return self._symbol

    def GetFormalCharge(self) -> int:
        return self._charge


class _DummyMol:
    def __init__(self, symbols: list[str]) -> None:
        self._atoms = [_DummyAtom(sym) for sym in symbols]

    def GetAtoms(self):
        return self._atoms


class _DummyGCN(torch.nn.Module):
    def forward(self, X, A, deg):  # noqa: N803
        return torch.ones((X.shape[0], 4), dtype=torch.float32)


class _DummyCRBM(torch.nn.Module):
    def __init__(self, energies: list[float]) -> None:
        super().__init__()
        self._energies = list(energies)
        self._idx = 0

    def target_free_energy(self, prop, bin_index, f_t):
        value = self._energies[self._idx]
        self._idx += 1
        return torch.tensor([value], dtype=torch.float32)


@pytest.mark.parametrize("variant", VARIANTS)
def test_trapezoid_integrate_works_without_numpy_trapz(variant: str, monkeypatch) -> None:
    """NumPy 2.x removed np.trapz; integration must not eagerly look up np.trapz."""
    with _load_designer_module(variant) as designer_mod:
        numpy2_stub = types.SimpleNamespace(
            trapezoid=lambda y, x: float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))
        )
        monkeypatch.setattr(designer_mod, "np", numpy2_stub)

        y = np.array([-1.0, -3.0, -5.0], dtype=np.float64)
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        assert designer_mod._trapezoid_integrate(y, x) == pytest.approx(-3.0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_trapezoid_integrate_falls_back_to_numpy_trapz(variant: str, monkeypatch) -> None:
    """NumPy 1.x environments without np.trapezoid still fall back to np.trapz."""
    with _load_designer_module(variant) as designer_mod:
        numpy1_stub = types.SimpleNamespace(
            trapz=lambda y, x: float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))
        )
        monkeypatch.setattr(designer_mod, "np", numpy1_stub)

        y = np.array([1.0, 0.5, 0.0], dtype=np.float64)
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        assert designer_mod._trapezoid_integrate(y, x) == pytest.approx(0.5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_molecular_designer_design_computes_trajectory_auc_on_numpy2(
    variant: str, monkeypatch
) -> None:
    """MolecularDesigner.design() completes trajectory AUC computation on NumPy 2.x."""
    with _load_designer_module(variant) as designer_mod:
        fake_chem = types.SimpleNamespace(MolFromSmiles=lambda smi: _DummyMol(["C", "C"]))
        fake_rdkit = types.ModuleType("rdkit")
        fake_rdkit.Chem = fake_chem
        monkeypatch.setitem(sys.modules, "rdkit", fake_rdkit)

        monkeypatch.setattr(
            designer_mod,
            "mol_to_graph",
            lambda smi: (
                np.ones((2, 9), dtype=np.float32),
                np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
                np.array([1, 1], dtype=np.int32),
            ),
        )
        monkeypatch.setattr(
            designer_mod,
            "adj_to_smiles",
            lambda atom_symbols, adj, formal_charges=None: "CC",
        )
        monkeypatch.setattr(
            designer_mod,
            "compute_rdkit_props",
            lambda smi: {"qed": 0.77, "logp": 1.0, "sas": 2.0},
        )

        designer = designer_mod.MolecularDesigner(_DummyGCN(), _DummyCRBM([-2.0, -4.0]))
        result = designer.design(
            ref_smiles="CC",
            target_prop="qed",
            target_range=(0.759, 0.790),
            reference_id="R00",
            qubo_mode="strict",
            n_explore=2,
            n_optimize=0,
            sa_reads=1,
            sa_sweeps=10,
            exploration_bitstrings=["1", "1"],
        )

        assert len(result.trajectory) == 2
        assert result.trajectory[-1]["best_free_energy"] == pytest.approx(-4.0)
        assert result.trajectory[-1]["auc_best_free_energy_normalized_time"] == pytest.approx(-3.0)
        assert result.trajectory[-1]["auc_normalized_best_fe_regret"] == pytest.approx(0.5)
