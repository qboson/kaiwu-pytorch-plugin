"""Regression tests for scale-invariant QUBO construction in QDEQ._sample_coefficients."""

from __future__ import annotations

from fractions import Fraction
import itertools
import math

import numpy as np
import pytest
import torch
from torch import nn

import kaiwu as kw
from kaiwu.torch_plugin._kaiwu_compat import qubo_matrix_to_ising_matrix
from kaiwu.torch_plugin.qdeq import QDEQ, QDEQConfig, _safe_scale, _sample_coefficients


class RecordingExhaustiveSampler:
    """Records every submitted Ising matrix and returns all 2^n spin states."""

    def __init__(self, *, reverse: bool = False) -> None:
        self.reverse = reverse
        self.matrices: list[np.ndarray] = []

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Record the Ising matrix and return all spin assignments (aux spin = +1)."""
        self.matrices.append(np.array(ising_mat, copy=True))
        n_bits = ising_mat.shape[0] - 1
        rows = [
            list(bits) + [1.0]
            for bits in itertools.product((-1.0, 1.0), repeat=n_bits)
        ]
        if self.reverse:
            rows.reverse()
        # Place an endpoint state first so candidate selection is always exercised.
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


@pytest.mark.parametrize("reverse", [False, True])
def test_single_bit_large_diagonal_preserves_linear_field_and_sign(reverse: bool) -> None:
    """For 1-bit encoding, huge constant H[0, 0] must not swallow the linear field."""
    g_mat = torch.tensor([[float(2**60)]], dtype=torch.float64)
    residual = torch.tensor([1.0], dtype=torch.float64)
    cfg = QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=1.0)
    sampler = RecordingExhaustiveSampler(reverse=reverse)

    coeff = _sample_coefficients(g_mat, residual, math.hypot(1.0), sampler, cfg)

    assert coeff is not None
    ising = sampler.matrices[0]
    assert np.all(np.isfinite(ising))
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(ising[0, 1], -1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(coeff, np.array([-1.0]), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_orthogonal_tiny_jacobian_keeps_quadratic_coupling_without_underflow(
    reverse: bool,
) -> None:
    """When G @ r == 0 and ||G|| == 1e-200, quadratic spin coupling must not underflow."""
    g_mat = torch.tensor([[0.0, 1e-200]], dtype=torch.float64)
    residual = torch.tensor([1.0, 0.0], dtype=torch.float64)
    cfg = QDEQConfig(num_basis=1, coeff_bits=2, coeff_range=1.0)
    sampler = RecordingExhaustiveSampler(reverse=reverse)

    coeff = _sample_coefficients(g_mat, residual, math.hypot(1.0, 0.0), sampler, cfg)

    assert coeff is not None
    ising = sampler.matrices[0]
    assert np.all(np.isfinite(ising))
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(ising[0, 1], -1.0, rtol=0.0, atol=1e-12)
    assert np.all(ising[:2, 2] == 0.0)
    assert np.isclose(abs(float(coeff[0])), 1.0 / 3.0, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_near_max_residual_scale_avoids_spurious_intermediate_overflow(
    reverse: bool,
) -> None:
    """coeff_range * residual_norm / sqrt(num_basis) must not overflow when its ratio is finite."""
    g_mat = torch.tensor([[1.0], [0.0], [0.0], [0.0]], dtype=torch.float64)
    residual = torch.tensor([1e308], dtype=torch.float64)
    cfg = QDEQConfig(num_basis=4, coeff_bits=1, coeff_range=2.0)
    sampler = RecordingExhaustiveSampler(reverse=reverse)

    coeff = _sample_coefficients(g_mat, residual, math.hypot(1e308), sampler, cfg)

    assert coeff is not None
    assert np.all(np.isfinite(coeff))
    assert len(sampler.matrices) == 1
    ising = sampler.matrices[0]
    assert np.all(np.isfinite(ising))
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(coeff[0], -1e308, rtol=1e-12, atol=0.0)

    # Genuine half-width overflow (2 * 1e308 / sqrt(1) > DBL_MAX) still returns None cleanly.
    overflow_cfg = QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=2.0)
    overflow_sampler = RecordingExhaustiveSampler(reverse=reverse)
    overflow_coeff = _sample_coefficients(
        torch.tensor([[1.0]], dtype=torch.float64),
        residual,
        math.hypot(1e308),
        overflow_sampler,
        overflow_cfg,
    )
    assert overflow_coeff is None
    assert len(overflow_sampler.matrices) == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_single_bit_huge_diagonal_does_not_mask_off_diagonal_coupling(
    reverse: bool,
) -> None:
    """Constant H[0, 0] in 1-bit mode must not drown out a smaller varying H[1, 2] coupling."""
    g_mat = torch.tensor(
        [[1e200, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
        dtype=torch.float64,
    )
    residual = torch.zeros(3, dtype=torch.float64)
    cfg = QDEQConfig(num_basis=3, coeff_bits=1, coeff_range=1.0)
    sampler = RecordingExhaustiveSampler(reverse=reverse)

    coeff = _sample_coefficients(g_mat, residual, 1.0, sampler, cfg)

    assert coeff is not None
    ising = sampler.matrices[0]
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(ising[1, 2], -1.0, rtol=0.0, atol=1e-12)
    # scale = 1 / sqrt(3), so opposite-sign optimal spins give coeff[1] * coeff[2] == -1/3.
    assert np.isclose(coeff[1] * coeff[2], -1.0 / 3.0, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_cancelling_dot_product_recovers_exact_residual_direction(reverse: bool) -> None:
    """Exact cancellation inside G @ r must preserve a surviving tiny component."""
    g_mat = torch.tensor([[1e200, -1e200, 1e-200]], dtype=torch.float64)
    residual = torch.tensor([1e200, 1e200, 1e-200], dtype=torch.float64)
    cfg = QDEQConfig(num_basis=1, coeff_bits=1, coeff_range=1.0)
    sampler = RecordingExhaustiveSampler(reverse=reverse)

    coeff = _sample_coefficients(g_mat, residual, 1.0, sampler, cfg)

    assert coeff is not None
    ising = sampler.matrices[0]
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(ising[0, 1], -1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(coeff, np.array([-1.0]), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "num_basis, coeff_bits",
    [(1, 1), (1, 3), (2, 1), (2, 3), (3, 2)],
)
def test_direct_spin_ising_matches_sdk_qubo_conversion_on_well_conditioned_problems(
    num_basis: int, coeff_bits: int
) -> None:
    """Direct spin assembly must agree with qubo_matrix_to_ising_matrix on O(1) problems."""
    rng = np.random.default_rng(100 + num_basis * 10 + coeff_bits)
    g_np = rng.normal(size=(num_basis, 5))
    r_np = rng.normal(size=(5,))
    cfg = QDEQConfig(num_basis=num_basis, coeff_bits=coeff_bits, coeff_range=2.0)
    r_norm = float(np.linalg.norm(r_np))
    scale = cfg.coeff_range * r_norm / math.sqrt(num_basis)

    hess = g_np @ g_np.T
    grad = g_np @ r_np
    offset = np.full(num_basis, -scale)
    enc = np.kron(
        np.eye(num_basis),
        2.0 * scale / (2**coeff_bits - 1) * 2.0 ** np.arange(coeff_bits),
    )
    qubo_mat = enc.T @ hess @ enc / 2.0 + np.diag(enc.T @ (hess @ offset + grad))
    ref_ising, _ = qubo_matrix_to_ising_matrix(qubo_mat)
    ref_ising = ref_ising / float(np.abs(ref_ising).max())

    sampler = RecordingExhaustiveSampler()
    _sample_coefficients(
        torch.tensor(g_np, dtype=torch.float64),
        torch.tensor(r_np, dtype=torch.float64),
        r_norm,
        sampler,
        cfg,
    )
    np.testing.assert_allclose(sampler.matrices[0], ref_ising, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_binary64_dynamic_range_negative_control_and_exact_candidate_refinement(
    reverse: bool,
) -> None:
    """When a field underflows below 1.0 in binary64, matrix stays finite and refiner still wins."""
    g_mat = torch.tensor([[1e200, 0.0]], dtype=torch.float64)
    residual = torch.tensor([1e-200, 1.0], dtype=torch.float64)
    cfg = QDEQConfig(num_basis=1, coeff_bits=2, coeff_range=1.0)
    sampler = RecordingExhaustiveSampler(reverse=reverse)

    coeff = _sample_coefficients(g_mat, residual, math.hypot(1e-200, 1.0), sampler, cfg)

    assert coeff is not None
    ising = sampler.matrices[0]
    assert np.all(np.isfinite(ising))
    assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
    assert np.isclose(ising[0, 1], -1.0, rtol=0.0, atol=1e-12)
    # The 3e-400 distinguishing field cannot be represented alongside 1.0 in binary64.
    assert np.all(ising[:2, 2] == 0.0)
    # Candidate refinement over the tied optimal pool still picks the exact physical minimizer.
    assert np.isclose(float(coeff[0]), -1.0 / 3.0, rtol=1e-12, atol=0.0)


def _exact_residual_sq(g_np: np.ndarray, r_np: np.ndarray, coeffs: np.ndarray) -> Fraction:
    """Computes exact rational ``||r + G^T a||_2^2`` for verification."""
    a_frac = [Fraction(float(val)) for val in coeffs]
    total = Fraction(0)
    for col_idx in range(r_np.shape[0]):
        val = Fraction(float(r_np[col_idx]))
        for row_idx, coeff_val in enumerate(a_frac):
            val += Fraction(float(g_np[row_idx, col_idx])) * coeff_val
        total += val * val
    return total


def test_seeded_exhaustive_grids_match_exact_fraction_optimum_in_both_orders() -> None:
    """Across 160 seeded mixed-scale grids, chosen coefficients match exact physical optima."""
    rng = np.random.default_rng(20261204)
    for seed in range(160):
        num_basis = int(rng.choice([1, 2, 3]))
        bits = int(rng.choice([1, 2, 3] if num_basis <= 2 else [1, 2]))
        dim = int(rng.choice([1, 2, 3, 5]))
        radius = float(rng.choice([0.5, 1.0, 2.0, 4.0]))

        regime = seed % 8
        if regime == 0:
            g_np = rng.normal(size=(num_basis, dim))
            r_np = rng.normal(size=(dim,))
        elif regime == 1:
            exps = rng.integers(-220, 220, size=(num_basis, 1))
            g_np = rng.normal(size=(num_basis, dim)) * (2.0 ** exps)
            r_np = rng.normal(size=(dim,)) * (2.0 ** int(rng.integers(-220, 220)))
        elif regime == 2:
            g_np = rng.normal(size=(num_basis, dim)) * (2.0 ** int(rng.integers(60, 200)))
            r_np = rng.normal(size=(dim,)) * (2.0 ** int(rng.integers(-60, 10)))
        elif regime == 3:
            width = max(dim, 2)
            g_np = np.zeros((num_basis, width), dtype=np.float64)
            r_np = np.zeros(width, dtype=np.float64)
            r_np[0] = float(rng.choice([-1.0, 1.0])) * (2.0 ** int(rng.integers(-100, 100)))
            g_np[:, 1:] = rng.normal(size=(num_basis, width - 1)) * (
                2.0 ** int(rng.integers(-700, -300))
            )
        elif regime == 4:
            g_np = rng.normal(size=(num_basis, dim))
            r_np = rng.normal(size=(dim,)) * (2.0 ** int(rng.integers(900, 1020)))
        elif regime == 5:
            base = rng.normal(size=(dim,)) * (2.0 ** int(rng.integers(50, 150)))
            g_np = np.tile(base, (num_basis, 1))
            if num_basis >= 2:
                g_np[1] = -g_np[0] + rng.normal(size=(dim,)) * (2.0 ** int(rng.integers(-20, 20)))
            r_np = rng.normal(size=(dim,)) * (2.0 ** int(rng.integers(-20, 20)))
        elif regime == 6:
            width = max(dim, 3)
            g_np = rng.normal(size=(num_basis, width))
            r_np = rng.normal(size=(width,))
            big = 2.0 ** int(rng.integers(100, 300))
            g_np[:, 0] = big
            g_np[:, 1] = -big
            r_np[0] = big
            r_np[1] = big
        else:
            g_np = rng.normal(size=(num_basis, dim)) * (2.0 ** int(rng.integers(-600, -200)))
            r_np = rng.normal(size=(dim,)) * (2.0 ** int(rng.integers(-600, -200)))

        r_max = float(np.abs(r_np).max())
        r_norm = r_max * float(np.linalg.norm(r_np / r_max)) if r_max > 0.0 else 0.0
        if not math.isfinite(r_norm):
            r_norm = r_max
        scale = _safe_scale(radius, r_norm, num_basis)
        if scale is None:
            radius = 0.5
            scale = _safe_scale(radius, r_norm, num_basis)
        assert scale is not None and math.isfinite(scale)

        cfg = QDEQConfig(num_basis=num_basis, coeff_bits=bits, coeff_range=radius)
        denom = float((1 << bits) - 1)
        weights = np.ldexp(1.0, np.arange(bits, dtype=np.intc))
        best_exact: Fraction | None = None
        for spin_bits in itertools.product((-1.0, 1.0), repeat=num_basis * bits):
            sig = np.asarray(spin_bits, dtype=np.float64).reshape(num_basis, bits)
            cand = scale * ((sig @ weights) / denom)
            obj = _exact_residual_sq(g_np, r_np, cand)
            if best_exact is None or obj < best_exact:
                best_exact = obj

        g_t = torch.tensor(g_np, dtype=torch.float64)
        r_t = torch.tensor(r_np, dtype=torch.float64)
        for reverse in (False, True):
            sampler = RecordingExhaustiveSampler(reverse=reverse)
            coeff = _sample_coefficients(g_t, r_t, r_norm, sampler, cfg)
            assert coeff is not None and np.all(np.isfinite(coeff))
            ising = sampler.matrices[0]
            assert np.all(np.isfinite(ising))
            np.testing.assert_array_equal(ising, ising.T)
            np.testing.assert_array_equal(np.diag(ising), np.zeros(ising.shape[0]))
            if np.any(ising):
                assert np.isclose(np.abs(ising).max(), 1.0, rtol=0.0, atol=1e-12)
            assert _exact_residual_sq(g_np, r_np, coeff) == best_exact
