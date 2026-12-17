"""Regression tests for spin-encoded warm-start vectors in molecular_design."""

from contextlib import contextmanager
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import kaiwu as kw
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("cim_sa", "sqa")
MODES = ("none", "gauge", "permute", "gauge_permute")


@contextmanager
def _variant_modules(variant: str):
    """Import qc_mol_design optimization modules for one molecular_design variant."""
    variant_root = str(REPO_ROOT / "example" / "molecular_design" / variant)
    saved_modules = {
        name: mod
        for name, mod in sys.modules.items()
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    for name in list(saved_modules):
        del sys.modules[name]
    sys.path.insert(0, variant_root)
    try:
        spin_encoding = importlib.import_module("qc_mol_design.optimization.spin_encoding")
        cim_precision = importlib.import_module("qc_mol_design.optimization.cim_precision")
        qubo = importlib.import_module("qc_mol_design.optimization.qubo")
        yield spin_encoding, cim_precision, qubo
    finally:
        if variant_root in sys.path:
            sys.path.remove(variant_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                del sys.modules[name]
        sys.modules.update(saved_modules)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("mode", MODES)
def test_physical_spins_roundtrip_and_energy_invariance(variant, mode):
    """physical_spins must invert logical_spins and preserve Ising energy."""
    with _variant_modules(variant) as (spin_encoding, _, _):
        rng = np.random.default_rng(7)
        raw = rng.integers(-20, 20, size=(6, 6))
        logical_mat = (np.triu(raw, 1) + np.triu(raw, 1).T).astype(np.float64)
        prepared = spin_encoding.encode_prepared(
            {"ising": logical_mat, "metadata": {}}, mode=mode, seed=13
        )
        phys_mat = spin_encoding.physical_matrix(logical_mat, prepared)

        s_logical = np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])
        s_physical = spin_encoding.physical_spins(s_logical, prepared)
        assert s_physical.shape == s_logical.shape

        decoded = spin_encoding.logical_spins(s_physical, prepared)[0]
        np.testing.assert_array_equal(decoded, s_logical)

        logical_energy = -float(s_logical @ logical_mat @ s_logical)
        physical_energy = -float(s_physical @ phys_mat @ s_physical)
        assert physical_energy == pytest.approx(logical_energy)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("mode", MODES)
def test_solve_kaiwu_encodes_warm_start_into_physical_basis(variant, mode):
    """_solve_kaiwu must transform init_solution into the physical spin basis."""
    with _variant_modules(variant) as (spin_encoding, cim_precision, qubo):
        structure = np.array(
            [
                [-2.0, 1.0, 2.0, 0.0],
                [0.0, -2.0, 1.0, 2.0],
                [0.0, 0.0, -2.0, 1.0],
                [0.0, 0.0, 0.0, -2.0],
            ],
            dtype=np.float64,
        )
        beta = np.array([0.25, -0.5, 0.75, -0.25], dtype=np.float64)
        Q, prepared = cim_precision.prepare_balanced_qubo(structure, beta=beta)
        prepared = spin_encoding.encode_prepared(prepared, mode=mode, seed=42)

        init_dict = {0: 1, 1: 0, 2: 1, 3: 0}
        expected_logical = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
        expected_physical = spin_encoding.physical_spins(expected_logical, prepared)
        expected_energy = -float(
            expected_logical @ prepared["ising"] @ expected_logical
        )

        captured = {}

        class EchoSA:
            def __init__(self, **_kwargs):
                pass

            def solve(self, ising_matrix, init_solution=None):
                captured["matrix"] = np.asarray(ising_matrix, dtype=np.float64)
                captured["init"] = np.asarray(init_solution, dtype=np.float64)
                return captured["init"][None, :]

        with (
            patch.object(qubo, "_ensure_kaiwu_license", lambda: None),
            patch.object(kw.classical, "SimulatedAnnealingOptimizer", EchoSA),
        ):
            results = qubo._solve_kaiwu(
                Q,
                num_reads=4,
                num_sweeps=10,
                initial_states=[init_dict],
                prepared=prepared,
            )

        np.testing.assert_array_equal(captured["init"], expected_physical)
        physical_energy = -float(
            captured["init"] @ captured["matrix"] @ captured["init"]
        )
        assert physical_energy == pytest.approx(expected_energy)
        assert results == [init_dict]
