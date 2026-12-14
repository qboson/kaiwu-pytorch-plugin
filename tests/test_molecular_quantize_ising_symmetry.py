"""Regression tests verifying quantize_ising always returns a strictly symmetric matrix."""

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_cim_hardware_module(variant: str):
    opt_dir = (
        _ROOT
        / "example"
        / "molecular_design"
        / variant
        / "qc_mol_design"
        / "optimization"
    )
    pkg_name = f"_test_qc_mol_design_opt_{variant}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(opt_dir)]

    spin_name = f"{pkg_name}.spin_encoding"
    mod_name = f"{pkg_name}.cim_hardware"
    spec = importlib.util.spec_from_file_location(mod_name, opt_dir / "cim_hardware.py")
    module = importlib.util.module_from_spec(spec)

    sys.modules[pkg_name] = pkg
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)
        sys.modules.pop(spin_name, None)
        sys.modules.pop(pkg_name, None)
    return module


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_quantize_ising_symmetrizes_across_half_integer_boundary(variant: str) -> None:
    cim_hw = _load_cim_hardware_module(variant)
    # Passes np.allclose(matrix, matrix.T), but entries straddle 10.5 so naive
    # element-wise np.rint produces asymmetric integers (10 vs 11).
    matrix = np.array(
        [
            [0.0, 10.4999999, 15.0],
            [10.5000001, 0.0, 0.0],
            [15.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(matrix, matrix.T)

    bits = 5
    limit = 2 ** (bits - 1) - 1
    quantized, stats = cim_hw.quantize_ising(matrix, bits)

    assert quantized.dtype == np.int64
    assert quantized.shape == matrix.shape
    assert np.array_equal(quantized, quantized.T)
    assert not np.any(quantized.diagonal())
    assert int(np.abs(quantized).max()) <= limit

    # Must satisfy solve_hardware's prepared-matrix quantization error check.
    expected_error = quantized / stats["scale"] - matrix
    assert np.isclose(
        np.abs(expected_error).max(),
        stats["quantization_max_abs_error"],
        atol=1e-9,
    )


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_quantize_ising_14bit_scaled_half_integer_and_max_bound(variant: str) -> None:
    cim_hw = _load_cim_hardware_module(variant)
    bits = 14
    limit = 2 ** (bits - 1) - 1  # 8191
    # Pick off-diagonal values that land on either side of 4095.5 after scaling,
    # and a slightly asymmetric max pair around 1.0.
    half_val = 4095.5 / limit
    eps = 1e-9
    matrix = np.array(
        [
            [3.5, half_val - eps, 1.0 + eps],
            [half_val + eps, -2.0, -half_val + eps],
            [1.0 - eps, -half_val - eps, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(matrix, matrix.T)

    quantized, stats = cim_hw.quantize_ising(matrix, bits)

    assert np.array_equal(quantized, quantized.T)
    assert not np.any(quantized.diagonal())
    assert int(np.abs(quantized).max()) <= limit

    zero_diag = matrix.copy()
    np.fill_diagonal(zero_diag, 0.0)
    expected_error = quantized / stats["scale"] - zero_diag
    assert np.isclose(
        np.abs(expected_error).max(),
        stats["quantization_max_abs_error"],
        atol=1e-9,
    )


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_quantize_ising_zero_matrix_and_validation(variant: str) -> None:
    cim_hw = _load_cim_hardware_module(variant)

    zeros = np.zeros((3, 3), dtype=np.float64)
    quantized, stats = cim_hw.quantize_ising(zeros, 14)
    assert np.array_equal(quantized, np.zeros((3, 3), dtype=np.int64))
    assert stats["scale"] == 1.0
    assert stats["quantization_max_abs_error"] == 0.0

    asymmetric = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="symmetric"):
        cim_hw.quantize_ising(asymmetric, 14)

    with pytest.raises(ValueError, match="bit width"):
        cim_hw.quantize_ising(zeros, 1)
