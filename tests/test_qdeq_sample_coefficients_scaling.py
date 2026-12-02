"""Regression tests for scale-invariant QUBO construction in QDEQ._sample_coefficients."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from torch import nn

import kaiwu as kw
from kaiwu.torch_plugin.qdeq import QDEQ, QDEQConfig, _sample_coefficients


class RecordingExhaustiveSampler:
    """Records every submitted Ising matrix and returns all 2^n spin states."""

    def __init__(self) -> None:
        self.matrices: list[np.ndarray] = []

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Record the Ising matrix and return all spin assignments (aux spin = +1)."""
        self.matrices.append(np.array(ising_mat, copy=True))
        n_bits = ising_mat.shape[0] - 1
        rows = [
            list(bits) + [1.0]
            for bits in itertools.product((-1.0, 1.0), repeat=n_bits)
        ]
        # Place the worst/arbitrary state first so argmin selection is exercised.
        return np.asarray(rows, dtype=np.float64)


class BoltzmannExactSampler:
    """Offline finite-temperature sampler sensitive to Ising energy scale.

    Draws the argmax of ``beta * s^T J s`` only when energy gaps exceed a
    fixed temperature threshold, modeling fixed-temperature SA / quantized CIM
    whose effective temperature does not shrink with unnormalized matrices.
    """

    def __init__(self, min_energy_gap: float = 1e-2) -> None:
        self.min_energy_gap = min_energy_gap
        self.matrices: list[np.ndarray] = []

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return the optimal spin row only if the matrix carries usable dynamic range."""
        self.matrices.append(np.array(ising_mat, copy=True))
        n_bits = ising_mat.shape[0] - 1
        rows = np.asarray(
            [
                list(bits) + [1.0]
                for bits in itertools.product((-1.0, 1.0), repeat=n_bits)
            ],
            dtype=np.float64,
        )
        energies = np.einsum("bi,ij,bj->b", rows, ising_mat, rows)
        if float(energies.max() - energies.min()) < self.min_energy_gap:
            # Below solver resolution/temperature floor: return the worst spin row.
            return rows[[int(np.argmin(energies))]]
        return rows[[int(np.argmax(energies))]]


def _base_problem() -> tuple[torch.Tensor, torch.Tensor, QDEQConfig]:
    g_mat = torch.tensor(
        [[1.0, 0.25, -0.5], [-0.3, 0.9, 0.4]],
        dtype=torch.float64,
    )
    residual = torch.tensor([0.8, -0.6, 0.3], dtype=torch.float64)
    cfg = QDEQConfig(num_basis=2, coeff_bits=3, coeff_range=2.0)
    return g_mat, residual, cfg


@pytest.mark.parametrize("r_scale", [1e-7, 1e-8, 1e-10, 1e-140, 1e-220])
def test_small_residuals_keep_unit_normalized_ising_matrix_and_exact_scale_equivariance(
    r_scale: float,
) -> None:
    """Small residuals must not collapse Ising matrix scale below 1.0 or lose argmin."""
    g_mat, base_res, cfg = _base_problem()

    ref_sampler = RecordingExhaustiveSampler()
    ref_norm = float(base_res.norm().item())
    ref_coeff = _sample_coefficients(g_mat, base_res, ref_norm, ref_sampler, cfg)
    assert ref_coeff is not None
    ref_ising = ref_sampler.matrices[-1]
    assert np.isclose(np.abs(ref_ising).max(), 1.0, rtol=0.0, atol=1e-12)

    scaled_res = base_res * r_scale
    # Use the exact scaled norm (r_scale * ||base_res||) so naive squaring in
    # torch.norm() does not itself underflow at 1e-220 before entering the helper.
    scaled_norm = ref_norm * r_scale
    sampler = RecordingExhaustiveSampler()
    coeff = _sample_coefficients(g_mat, scaled_res, scaled_norm, sampler, cfg)

    assert coeff is not None
    ising = sampler.matrices[-1]
    assert np.all(np.isfinite(ising))
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ising, ref_ising, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(coeff / r_scale, ref_coeff, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "g_scale, r_scale",
    [
        (1e90, 1e90),
        (1e100, 1e80),
        (1e120, 1e60),
        (1e200, 1e200),
        (1e200, 1e-200),
        (1e-200, 1e200),
    ],
)
def test_large_and_extreme_scales_never_overflow_qubo_or_pass_nan_to_sampler(
    g_scale: float, r_scale: float
) -> None:
    """Finite high-magnitude inputs must produce finite normalized Ising matrices."""
    base_g, base_res, cfg = _base_problem()

    ref_sampler = RecordingExhaustiveSampler()
    ref_norm = float(base_res.norm().item())
    ref_coeff = _sample_coefficients(base_g, base_res, ref_norm, ref_sampler, cfg)
    assert ref_coeff is not None
    ref_ising = ref_sampler.matrices[-1]

    scaled_g = base_g * g_scale
    scaled_res = base_res * r_scale
    # Exact Euclidean norm without squaring overflow at 1e200 or underflow at 1e-200.
    r_norm = ref_norm * r_scale

    sampler = RecordingExhaustiveSampler()
    coeff = _sample_coefficients(scaled_g, scaled_res, r_norm, sampler, cfg)

    assert coeff is not None
    assert np.all(np.isfinite(coeff))
    assert len(sampler.matrices) == 1
    ising = sampler.matrices[0]
    assert np.all(np.isfinite(ising))
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)

    # When G and r are scaled by the same factor 1e200 while residual_norm stays O(1),
    # the scaled QUBO must match the unit-scale reference identically.
    if g_scale == 1e200 and r_scale == 1e200:
        inv_sampler = RecordingExhaustiveSampler()
        inv_coeff = _sample_coefficients(scaled_g, scaled_res, ref_norm, inv_sampler, cfg)
        assert inv_coeff is not None
        np.testing.assert_allclose(inv_sampler.matrices[0], ref_ising, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inv_coeff, ref_coeff, rtol=1e-12, atol=1e-12)


def test_equal_scale_high_magnitude_recovers_exact_scaled_argmin() -> None:
    """With G=1e0 and r=1e140..1e180 (all finite), QUBO must stay finite and recover s * ref."""
    base_g, base_res, cfg = _base_problem()
    ref_norm = float(base_res.norm().item())
    ref_sampler = RecordingExhaustiveSampler()
    ref_coeff = _sample_coefficients(base_g, base_res, ref_norm, ref_sampler, cfg)
    assert ref_coeff is not None

    for factor in (1e140, 1e180):
        scaled_res = base_res * factor
        sampler = RecordingExhaustiveSampler()
        coeff = _sample_coefficients(base_g, scaled_res, ref_norm * factor, sampler, cfg)
        assert coeff is not None
        assert np.all(np.isfinite(sampler.matrices[0]))
        assert np.isclose(np.abs(sampler.matrices[0]).max(), 1.0, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(
            sampler.matrices[0], ref_sampler.matrices[0], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(coeff / factor, ref_coeff, rtol=1e-12, atol=1e-12)


def test_qdeq_converges_at_small_scale_with_fixed_temperature_sampler() -> None:
    """QDEQ fixed-point solve must converge at 1e-8 scale when solver expects [-1, 1] Ising."""

    class ContractiveLinear(nn.Module):
        """Linear contraction z* = 2x."""

        def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            """Apply f(z, x) = 0.5 * z + x."""
            return 0.5 * z + x

    sampler = BoltzmannExactSampler(min_energy_gap=1e-2)
    cfg = QDEQConfig(
        f_thres=4,
        f_eps=1e-12,
        num_basis=2,
        coeff_bits=3,
        coeff_range=2.0,
        fd_eps=1e-9,
        stop_mode="rel",
    )
    model = QDEQ(ContractiveLinear(), sampler, cfg)
    x = torch.tensor([[1e-8, -0.5e-8]], dtype=torch.float64)
    torch.manual_seed(0)
    with torch.no_grad():
        out = model(x)

    exact = 2.0 * x
    rel_err = float((out - exact).norm().item() / exact.norm().item())
    assert rel_err < 0.05
    assert all(
        np.isclose(np.abs(mat).max(), 1.0, rtol=0.0, atol=1e-12)
        for mat in sampler.matrices
    )


def test_qdeq_with_sdk_bruteforce_optimizer_matches_across_scales() -> None:
    """Real Kaiwu BruteForceOptimizer recovers identical scaled steps at 1.0 and 1e-8."""
    g_mat, base_res, _ = _base_problem()
    cfg = QDEQConfig(num_basis=2, coeff_bits=3, coeff_range=2.0)
    bf = kw.classical.BruteForceOptimizer()

    c_unit = _sample_coefficients(g_mat, base_res, float(base_res.norm().item()), bf, cfg)
    c_small = _sample_coefficients(
        g_mat,
        base_res * 1e-8,
        float((base_res * 1e-8).norm().item()),
        bf,
        cfg,
    )
    assert c_unit is not None and c_small is not None
    np.testing.assert_allclose(c_small / 1e-8, c_unit, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "bad_kind",
    ["nan_g", "inf_g", "nan_r", "inf_r", "inf_norm", "nan_norm"],
)
def test_nonfinite_inputs_return_none_without_calling_sampler(bad_kind: str) -> None:
    """Non-finite G, residual, or residual_norm must return None before touching the sampler."""
    g_mat, residual, cfg = _base_problem()
    r_norm = float(residual.norm().item())
    if bad_kind == "nan_g":
        g_mat = g_mat.clone()
        g_mat[0, 0] = float("nan")
    elif bad_kind == "inf_g":
        g_mat = g_mat.clone()
        g_mat[0, 0] = float("inf")
    elif bad_kind == "nan_r":
        residual = residual.clone()
        residual[0] = float("nan")
    elif bad_kind == "inf_r":
        residual = residual.clone()
        residual[0] = float("-inf")
    elif bad_kind == "inf_norm":
        r_norm = float("inf")
    elif bad_kind == "nan_norm":
        r_norm = float("nan")

    sampler = RecordingExhaustiveSampler()
    assert _sample_coefficients(g_mat, residual, r_norm, sampler, cfg) is None
    assert len(sampler.matrices) == 0


def test_zero_jacobian_and_zero_residual_stay_finite() -> None:
    """Degenerate zero G or zero residual must not divide by zero or emit NaN."""
    g_mat, residual, cfg = _base_problem()

    sampler_zero_g = RecordingExhaustiveSampler()
    coeff_zero_g = _sample_coefficients(
        torch.zeros_like(g_mat), residual, float(residual.norm().item()), sampler_zero_g, cfg
    )
    assert coeff_zero_g is not None
    assert np.all(np.isfinite(coeff_zero_g))
    assert np.all(sampler_zero_g.matrices[0] == 0.0)

    sampler_zero_r = RecordingExhaustiveSampler()
    coeff_zero_r = _sample_coefficients(
        g_mat, torch.zeros_like(residual), 0.0, sampler_zero_r, cfg
    )
    assert coeff_zero_r is not None
    np.testing.assert_array_equal(coeff_zero_r, np.zeros(cfg.num_basis))
    assert np.all(sampler_zero_r.matrices[0] == 0.0)
