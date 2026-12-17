"""Regression tests for validating malformed CIM spin pools before logical decoding."""

from contextlib import contextmanager
import importlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

import kaiwu as kw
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
        cim_hardware = importlib.import_module("qc_mol_design.optimization.cim_hardware")
        yield spin_encoding, cim_precision, cim_hardware
    finally:
        if variant_root in sys.path:
            sys.path.remove(variant_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                del sys.modules[name]
        sys.modules.update(saved_modules)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize(
    "bad_pool",
    [
        np.array([], dtype=np.int8),
        np.empty((0, 5), dtype=np.int8),
        np.ones((2, 4), dtype=np.int8),  # missing auxiliary spin column
        np.ones((1, 2, 5), dtype=np.int8),  # 3D array
        np.zeros((2, 5), dtype=np.int8),  # invalid spin value 0
    ],
)
def test_solve_hardware_rejects_malformed_pool_with_runtime_error(
    variant, bad_pool, tmp_path
):
    """Malformed spin pools must raise RuntimeError even when spin-encoded."""
    with _variant_modules(variant) as (spin_encoding, cim_precision, cim_hardware):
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
        prepared = spin_encoding.encode_prepared(prepared, mode="gauge_permute", seed=7)

        class FakeCIM:
            def __init__(self, *args, **kwargs):
                pass

            def solve(self, _matrix):
                return bad_pool

        env = {
            "KAIWU_CIM_PROJECT_NO": "test-project",
            "KAIWU_CIM_RUN_ID": "test-run",
            "KAIWU_CIM_TASK_CONTEXT": "qed_0.5_0.6_ref0_0",
            "KAIWU_CIM_TASK_MODE": "quota",
            "KAIWU_CIM_BIT_WIDTH": "14",
            "KAIWU_CIM_CACHE_DIR": str(tmp_path),
        }
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(cim_hardware, "initialize_license", return_value=kw),
            patch.object(kw.cim, "CIMOptimizer", FakeCIM),
        ):
            with pytest.raises(RuntimeError, match="empty or malformed spin pool"):
                cim_hardware.solve_hardware(Q, num_reads=10, prepared=prepared)
