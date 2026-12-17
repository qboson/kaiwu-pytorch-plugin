"""Regression tests for cached spin-encoding and pool validation in sqa_solver."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _load_sqa_modules():
    """Import sqa_solver, spin_encoding, and config for the SQA variant."""
    variant_root = str(REPO_ROOT / "example" / "molecular_design" / "sqa")
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    for name in list(saved_modules):
        sys.modules.pop(name, None)

    sys.path.insert(0, variant_root)
    try:
        config_mod = importlib.import_module("qc_mol_design.config")
        spin_mod = importlib.import_module("qc_mol_design.optimization.spin_encoding")
        sqa_mod = importlib.import_module("qc_mol_design.optimization.sqa_solver")
        yield config_mod, spin_mod, sqa_mod
    finally:
        if variant_root in sys.path:
            sys.path.remove(variant_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _setup_budget_and_cache(
    tmp_path: Path,
    monkeypatch,
    config_mod,
    spin_mod,
    sqa_mod,
    *,
    spin_gauge_override=None,
    spin_perm_override=None,
    omit_encoding_keys: bool = False,
    spins_override=None,
    meta_reads_override: int = 10,
):
    Q = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    ising = np.zeros((3, 3), dtype=np.int64)
    cim_prepared = {
        "ising": ising,
        "metadata": {
            "precision_policy": "balanced_structure_exact_v1",
            "structural_integer_exact": True,
            "penalty_ratio": 4.0,
        },
    }

    seed = 42
    monkeypatch.setattr(config_mod.CFG, "seed", seed)
    sqa_mod._BUDGETS.clear()

    budget_path = tmp_path / "budget.json"
    budget_path.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "global_step": 0,
                        "solver_seed": seed,
                        "solver_repeats": 1,
                        "feasibility_batches": 1,
                        "candidate_reads": 10,
                        "sampling_regime": "single_call",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "sqa_cache"
    call_dir = cache_dir / "calls"
    call_dir.mkdir(parents=True, exist_ok=True)

    prepared = spin_mod.encode_prepared(cim_prepared, "gauge", seed)
    matrix = spin_mod.physical_matrix(prepared["ising"], prepared)

    spins = (
        np.ones((10, 3), dtype=np.int8)
        if spins_override is None
        else spins_override
    )
    npz_payload = {
        "qubo": Q,
        "physical_ising": matrix,
        "spins": spins,
    }
    if not omit_encoding_keys:
        npz_payload["spin_gauge"] = (
            prepared["spin_gauge"]
            if spin_gauge_override is None
            else spin_gauge_override
        )
        npz_payload["spin_permutation"] = (
            prepared["spin_permutation"]
            if spin_perm_override is None
            else spin_perm_override
        )

    cache_file = call_dir / "step000_batch0_repeat0.npz"
    with cache_file.open("wb") as handle:
        np.savez_compressed(handle, **npz_payload)

    meta_file = cache_file.with_suffix(".json")
    meta_file.write_text(
        json.dumps({"seed": seed, "sweeps": 1000, "reads": meta_reads_override}),
        encoding="utf-8",
    )

    monkeypatch.setenv("QC_QUBO_SOLVER", "sqa")
    monkeypatch.setenv("QC_SPIN_ENCODING", "gauge")
    monkeypatch.setenv("QC_SQA_BUDGET_FILE", str(budget_path))
    monkeypatch.setenv("QC_SQA_STEP", "0")
    monkeypatch.setenv("QC_SQA_CACHE_DIR", str(cache_dir))

    return Q, cim_prepared, prepared


def test_solve_budgeted_accepts_valid_cached_pool(tmp_path: Path, monkeypatch) -> None:
    """Valid cached SQA artifacts with matching encoding decode cleanly."""
    with _load_sqa_modules() as (config_mod, spin_mod, sqa_mod):
        Q, cim_prepared, _ = _setup_budget_and_cache(
            tmp_path, monkeypatch, config_mod, spin_mod, sqa_mod
        )
        samples = sqa_mod.solve_budgeted(Q, 10, 1000, cim_prepared)
        assert len(samples) == 10
        assert sqa_mod.LAST_CALL["sqa_cache_reused"] is True


def test_solve_budgeted_rejects_mismatched_cached_spin_gauge(
    tmp_path: Path, monkeypatch
) -> None:
    """Cached pool with a different spin_gauge must be rejected even if physical_ising matches."""
    with _load_sqa_modules() as (config_mod, spin_mod, sqa_mod):
        Q, cim_prepared, prepared = _setup_budget_and_cache(
            tmp_path,
            monkeypatch,
            config_mod,
            spin_mod,
            sqa_mod,
            spin_gauge_override=-np.ones(3, dtype=np.int8),
        )
        # Ensure our override actually differs from prepared["spin_gauge"].
        if np.array_equal(-np.ones(3, dtype=np.int8), prepared["spin_gauge"]):
            Q, cim_prepared, _ = _setup_budget_and_cache(
                tmp_path,
                monkeypatch,
                config_mod,
                spin_mod,
                sqa_mod,
                spin_gauge_override=np.ones(3, dtype=np.int8),
            )
        with pytest.raises(RuntimeError, match="Cached SQA spin encoding changed"):
            sqa_mod.solve_budgeted(Q, 10, 1000, cim_prepared)


def test_solve_budgeted_rejects_mismatched_cached_spin_permutation(
    tmp_path: Path, monkeypatch
) -> None:
    """Cached pool with a different spin_permutation must be rejected."""
    with _load_sqa_modules() as (config_mod, spin_mod, sqa_mod):
        Q, cim_prepared, _ = _setup_budget_and_cache(
            tmp_path,
            monkeypatch,
            config_mod,
            spin_mod,
            sqa_mod,
            spin_perm_override=np.array([2, 1, 0], dtype=np.int64),
        )
        with pytest.raises(RuntimeError, match="Cached SQA spin encoding changed"):
            sqa_mod.solve_budgeted(Q, 10, 1000, cim_prepared)


def test_solve_budgeted_rejects_missing_cached_encoding_keys(
    tmp_path: Path, monkeypatch
) -> None:
    """Cached pool missing spin_gauge/spin_permutation must be rejected."""
    with _load_sqa_modules() as (config_mod, spin_mod, sqa_mod):
        Q, cim_prepared, _ = _setup_budget_and_cache(
            tmp_path,
            monkeypatch,
            config_mod,
            spin_mod,
            sqa_mod,
            omit_encoding_keys=True,
        )
        with pytest.raises(RuntimeError, match="Cached SQA spin encoding changed"):
            sqa_mod.solve_budgeted(Q, 10, 1000, cim_prepared)


def test_solve_budgeted_rejects_mismatched_cached_reads_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    """Cached metadata with wrong read count must fail before decoding."""
    with _load_sqa_modules() as (config_mod, spin_mod, sqa_mod):
        Q, cim_prepared, _ = _setup_budget_and_cache(
            tmp_path,
            monkeypatch,
            config_mod,
            spin_mod,
            sqa_mod,
            meta_reads_override=5,
        )
        with pytest.raises(RuntimeError, match="Cached SQA parameters changed"):
            sqa_mod.solve_budgeted(Q, 10, 1000, cim_prepared)


@pytest.mark.parametrize(
    "bad_spins",
    [
        np.ones((10, 2), dtype=np.int8),  # wrong column count
        np.zeros((10, 3), dtype=np.int8),  # non-{-1, 1} entries
    ],
)
def test_solve_budgeted_rejects_malformed_cached_spin_pool(
    tmp_path: Path, monkeypatch, bad_spins: np.ndarray
) -> None:
    """Malformed cached spins must raise RuntimeError before logical_spins()."""
    with _load_sqa_modules() as (config_mod, spin_mod, sqa_mod):
        Q, cim_prepared, _ = _setup_budget_and_cache(
            tmp_path,
            monkeypatch,
            config_mod,
            spin_mod,
            sqa_mod,
            spins_override=bad_spins,
        )
        with pytest.raises(RuntimeError, match="Cached SQA spin pool is malformed"):
            sqa_mod.solve_budgeted(Q, 10, 1000, cim_prepared)


def test_energy_model_rejects_empty_matrix_with_clear_value_error(monkeypatch) -> None:
    """Empty (0, 0) Ising matrix should raise the documented ValueError."""
    with _load_sqa_modules() as (_, _, sqa_mod):
        fake_dimod = types.ModuleType("dimod")
        fake_dimod.BinaryQuadraticModel = types.SimpleNamespace(
            from_ising=lambda h, J: (h, J)
        )
        monkeypatch.setitem(sys.modules, "dimod", fake_dimod)

        with pytest.raises(
            ValueError, match="Expected the symmetric zero-diagonal 14-bit CIM matrix"
        ):
            sqa_mod.energy_model(np.zeros((0, 0), dtype=np.int64))
