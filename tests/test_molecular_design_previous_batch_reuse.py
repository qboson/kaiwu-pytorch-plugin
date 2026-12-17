"""Regression tests for previous_batch run_id grouping in molecular_design."""

from contextlib import contextmanager
import importlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("cim_sa", "sqa")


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
        tuning_solver = importlib.import_module("qc_mol_design.optimization.tuning_solver")
        yield spin_encoding, cim_precision, tuning_solver
    finally:
        if variant_root in sys.path:
            sys.path.remove(variant_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                del sys.modules[name]
        sys.modules.update(saved_modules)


def _write_call(call_dir: Path, run_id: str, context: str, Q: np.ndarray, ising: np.ndarray):
    call_dir.mkdir(parents=True, exist_ok=True)
    (call_dir / "metadata.json").write_text(
        json.dumps({"run_id": run_id, "context": context}), encoding="utf-8"
    )
    np.savez_compressed(call_dir / "input.npz", qubo=Q, ising=ising)


@pytest.mark.parametrize("variant", VARIANTS)
def test_previous_batch_finds_complete_matching_run_among_stale_runs(variant, tmp_path):
    """A stale/partial run sharing the same context must not shadow a matching run."""
    with _variant_modules(variant) as (spin_encoding, cim_precision, tuning_solver):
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
        context = "qed_0.5_0.6_ref0_0"
        seed = 42
        encoding = "gauge"

        # Good run has all 3 matching repeats.
        for rep in range(3):
            enc = spin_encoding.encode_prepared(prepared, encoding, seed + rep * 100000)
            phys = spin_encoding.physical_matrix(enc["ising"], enc)
            _write_call(
                tmp_path / "calls" / f"a_good_rep{rep}",
                "run_good",
                f"{context}_rep{rep}",
                Q,
                phys,
            )

        # Stale run sorts AFTER good run and has a mismatched QUBO on rep0 only.
        _write_call(
            tmp_path / "calls" / "z_stale_rep0",
            "run_stale",
            f"{context}_rep0",
            Q * 2.0,
            prepared["ising"],
        )

        with patch.dict(os.environ, {"QC_FIRST_BATCH_REUSE_DIR": str(tmp_path)}):
            result = tuning_solver.previous_batch(
                Q, prepared, context, repeats=3, encoding=encoding, seed=seed
            )

        assert result == (str(tmp_path), "run_good")


@pytest.mark.parametrize("variant", VARIANTS)
def test_previous_batch_rejects_ambiguous_matching_runs(variant, tmp_path):
    """Two complete matching runs for the same batch must raise RuntimeError."""
    with _variant_modules(variant) as (spin_encoding, cim_precision, tuning_solver):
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
        context = "qed_0.5_0.6_ref0_0"
        seed = 42

        for run_id in ("run_1", "run_2"):
            for rep in range(2):
                enc = spin_encoding.encode_prepared(prepared, "none", seed + rep * 100000)
                phys = spin_encoding.physical_matrix(enc["ising"], enc)
                _write_call(
                    tmp_path / "calls" / f"{run_id}_rep{rep}",
                    run_id,
                    f"{context}_rep{rep}",
                    Q,
                    phys,
                )

        with patch.dict(os.environ, {"QC_FIRST_BATCH_REUSE_DIR": str(tmp_path)}):
            with pytest.raises(RuntimeError, match="Multiple matching run IDs"):
                tuning_solver.previous_batch(
                    Q, prepared, context, repeats=2, encoding="none", seed=seed
                )
