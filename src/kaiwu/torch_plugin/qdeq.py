# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Quantum-assisted Deep Equilibrium (QDEQ) layer.

A deep equilibrium layer replaces a stack of weight-tied layers with the
fixed point ``z* = layer(z*, x)`` of a single layer. ``QDEQ`` finds that fixed
point without autograd and computes gradients with the implicit function
theorem, so memory does not grow with the number of solver steps.

Each forward fixed-point update is chosen by solving a small Ising problem
with a Kaiwu SDK optimizer (simulated annealing or CIM), supplied by the
caller in the same way as for ``QVAE`` and ``EnergyModel``. The backward pass
solves the linear implicit-gradient equation with Anderson acceleration.

The backward Anderson solver and the Jacobian regulariser follow the DEQ
reference implementation (https://github.com/locuslab/deq), Copyright (c)
2019 CMU Locus Lab, released under the MIT License.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from .usage_stats import kpp_caller_context

__all__ = ["QDEQ", "QDEQConfig"]


@dataclass
class QDEQConfig:
    """Configuration for ``QDEQ``.

    Attributes:

        f_thres: Maximum number of forward solver steps.

        b_thres: Maximum number of backward solver steps.

        f_eps: Forward stopping tolerance.

        b_eps: Backward stopping tolerance.

        stop_mode: ``"rel"`` tracks ``||f(z) - z|| / ||f(z)||``;
            ``"abs"`` tracks ``||f(z) - z||``.

        num_basis: Search directions per Ising step.

        coeff_bits: Binary variables encoding each direction's coefficient.

        coeff_range: Half-width of each coefficient's range, in units of
            ``||f(z) - z|| / sqrt(num_basis)``.

        fd_eps: Step of the finite-difference Jacobian estimate.

        history_size: Past residuals and updates kept as search directions.

        anderson_m: Number of past iterates mixed by the backward Anderson solver.

        anderson_lam: Regularisation of the backward Anderson mixing problem.

        jac_loss_vecs: Probe vectors for the Jacobian regulariser stored in
            ``QDEQ.last_jac_loss``; ``0`` disables it.
    """

    f_thres: int = 12
    b_thres: int = 25
    f_eps: float = 1e-3
    b_eps: float = 1e-3
    stop_mode: str = "rel"
    num_basis: int = 8
    coeff_bits: int = 8
    coeff_range: float = 2.0
    fd_eps: float = 1e-3
    history_size: int = 4
    anderson_m: int = 6
    anderson_lam: float = 1e-4
    jac_loss_vecs: int = 0


def _residual_norms(residual: torch.Tensor, f_value: torch.Tensor) -> tuple[float, float]:
    """Returns the absolute and relative norms of a fixed-point residual.

    Args:
        residual: ``f(z) - z``.
        f_value: ``f(z)``, the denominator of the relative norm.

    Returns:
        tuple: ``||residual||`` and ``||residual|| / ||f_value||``.
    """
    abs_res = residual.norm().item()
    return abs_res, abs_res / (f_value.norm().item() + 1e-9)


def _anderson_solver(
    func: Callable[[torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    config: QDEQConfig,
    threshold: int,
    eps: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Finds ``z = func(z)`` by Anderson-accelerated iteration.

    Args:
        func: Fixed-point map; takes and returns tensors shaped like ``z0``.
        z0: Initial guess with the batch axis first.
        config: Supplies ``stop_mode``, ``anderson_m`` and ``anderson_lam``.
        threshold: Maximum number of iterations.
        eps: Stopping tolerance.

    Returns:
        tuple: The iterate with the lowest tracked residual, and a dict with
        ``"nstep"`` and ``"residual"``.
    """
    # Ring buffers of the last m iterates x_i and their images f(x_i), one row
    # per sample; each sample is mixed independently.
    bsz, m = z0.shape[0], max(config.anderson_m, 2)
    x_hist = torch.zeros(bsz, m, z0[0].numel(), dtype=z0.dtype, device=z0.device)
    f_hist = torch.zeros_like(x_hist)
    # Two plain fixed-point steps seed the history.
    x_hist[:, 0] = z0.reshape(bsz, -1)
    f_hist[:, 0] = func(z0).reshape(bsz, -1)
    x_hist[:, 1] = f_hist[:, 0]
    f_hist[:, 1] = func(f_hist[:, 0].reshape_as(z0)).reshape(bsz, -1)

    # Bordered system whose solution gives mixing weights summing to one.
    h_mat = torch.zeros(bsz, m + 1, m + 1, dtype=z0.dtype, device=z0.device)
    h_mat[:, 0, 1:] = h_mat[:, 1:, 0] = 1
    rhs = torch.zeros(bsz, m + 1, 1, dtype=z0.dtype, device=z0.device)
    rhs[:, 0] = 1

    best_z, best_res, nstep = z0, float("inf"), 0
    for k in range(2, max(threshold, 3)):
        n = min(k, m)
        # alpha = argmin ||sum_i alpha_i (f(x_i) - x_i)||^2  s.t.  sum_i alpha_i = 1.
        g_mat = f_hist[:, :n] - x_hist[:, :n]
        eye = torch.eye(n, dtype=z0.dtype, device=z0.device)[None]
        h_mat[:, 1 : n + 1, 1 : n + 1] = g_mat @ g_mat.transpose(1, 2) + config.anderson_lam * eye
        alpha = torch.linalg.solve(h_mat[:, : n + 1, : n + 1], rhs[:, : n + 1])[:, 1 : n + 1, 0]
        # The next iterate mixes the stored images and overwrites the oldest slot.
        x_hist[:, k % m] = (alpha[:, None] @ f_hist[:, :n])[:, 0]
        f_hist[:, k % m] = func(x_hist[:, k % m].reshape_as(z0)).reshape(bsz, -1)

        nstep = k - 1
        abs_res, rel_res = _residual_norms(f_hist[:, k % m] - x_hist[:, k % m], f_hist[:, k % m])
        tracked = rel_res if config.stop_mode == "rel" else abs_res
        # Iterations are not monotone, so the best iterate seen is returned.
        if tracked < best_res:
            best_res, best_z = tracked, x_hist[:, k % m].reshape_as(z0).clone()
        if tracked < eps:
            break
    return best_z, {"nstep": nstep, "residual": best_res}


def _ising_fixed_point_solver(
    func: Callable[[torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
    sampler: Any,
    config: QDEQConfig,
    threshold: int,
    eps: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Finds ``z = func(z)`` with update coefficients chosen by an Ising sampler.

    Each step forms the residual ``r = func(z) - z``, takes ``num_basis``
    directions ``V`` from ``-r`` and recent history, and estimates ``G = J V``
    (``J`` the Jacobian of the residual) by finite differences. The step
    ``z + V a`` minimising ``||r + G a||^2 / 2`` is a quadratic problem in
    ``a``; each coefficient is encoded by ``coeff_bits`` binary variables and
    the resulting QUBO is solved by ``sampler``.

    Args:
        func: Fixed-point map; takes and returns tensors shaped like ``z0``.
        z0: Initial guess.
        sampler: Kaiwu SDK optimizer; see ``QDEQ``.
        config: Supplies the Ising and stopping options.
        threshold: Maximum number of updates.
        eps: Stopping tolerance.

    Returns:
        tuple: The iterate with the lowest tracked residual, and a dict with
        ``"nstep"``, ``"residual"`` and ``"sampler_time"`` (seconds).
    """
    z, residual = z0, func(z0) - z0
    history_r, history_dz, history_dr = [], [], []
    best_z, best_res, nstep, sampler_time = z, float("inf"), 0, 0.0

    for step in range(threshold + 1):
        # Check the current iterate before deciding whether to take another step.
        abs_res, rel_res = _residual_norms(residual, residual + z)
        if not math.isfinite(abs_res):
            break
        tracked = rel_res if config.stop_mode == "rel" else abs_res
        if tracked < best_res:
            best_res, best_z = tracked, z
        if tracked < eps or step == threshold:
            break

        # G[i] = (r(z + h v_i) - r(z)) / h approximates J v_i for each direction v_i.
        basis = _search_directions(residual, history_r, history_dz, history_dr, config.num_basis)
        shifted = z + config.fd_eps * basis
        g_mat = torch.stack([(func(zs) - zs - residual).reshape(-1) for zs in shifted])
        g_mat = (g_mat / config.fd_eps).double()
        start = time.perf_counter()
        coeff = _sample_coefficients(g_mat, residual.reshape(-1).double(), abs_res, sampler, config)
        sampler_time += time.perf_counter() - start
        if coeff is None:
            break

        # z <- z + sum_i a_i v_i, then record the step for the next search directions.
        coeff = torch.as_tensor(coeff, dtype=z.dtype, device=z.device)
        delta = (coeff.view(-1, *[1] * z.ndim) * basis).sum(0)
        next_residual = func(z + delta) - (z + delta)
        history_r = (history_r + [residual])[-config.history_size :]
        history_dz = (history_dz + [delta])[-config.history_size :]
        history_dr = (history_dr + [next_residual - residual])[-config.history_size :]
        z, residual, nstep = z + delta, next_residual, step + 1

    return best_z, {"nstep": nstep, "residual": best_res, "sampler_time": sampler_time}


def _search_directions(residual, history_r, history_dz, history_dr, num_basis) -> torch.Tensor:
    """Builds the unit search directions of one Ising step.

    Directions are taken in order from ``-r``, past residuals and pairs of
    past updates and residual changes, newest first. Missing directions in
    the first steps are filled with random sign vectors.

    Args:
        residual: Current residual ``r = f(z) - z``.
        history_r: Past residuals, oldest first.
        history_dz: Past updates ``z_{k+1} - z_k``, oldest first.
        history_dr: Past residual changes ``r_{k+1} - r_k``, oldest first.
        num_basis: Number of directions to return.

    Returns:
        torch.Tensor: Directions of shape ``(num_basis, *residual.shape)``,
        each normalised to unit norm.
    """
    directions = [-residual, *reversed(history_r)]
    for dz, dr in zip(reversed(history_dz), reversed(history_dr)):
        directions += [dz, dr]
    directions = directions[:num_basis]
    while len(directions) < num_basis:
        directions.append(torch.randint_like(residual, 0, 2) * 2 - 1)
    return torch.stack([v / (v.norm() + 1e-9) for v in directions])


def _safe_scale(coeff_range: float, residual_norm: float, num_basis: int) -> float | None:
    """Computes ``coeff_range * residual_norm / sqrt(num_basis)`` without intermediate overflow."""
    coeff_range = float(coeff_range)
    residual_norm = float(residual_norm)
    if not (math.isfinite(coeff_range) and math.isfinite(residual_norm)):
        return None
    if coeff_range == 0.0 or residual_norm == 0.0:
        return 0.0
    m_range, e_range = math.frexp(coeff_range)
    m_norm, e_norm = math.frexp(residual_norm)
    m_root, e_root = math.frexp(math.sqrt(num_basis))
    m_scale, e_scale = math.frexp((m_range * m_norm) / m_root)
    try:
        scale = math.ldexp(m_scale, e_range + e_norm - e_root + e_scale)
    except OverflowError:
        return None
    return scale if math.isfinite(scale) else None


def _fraction_to_frexp(value: Fraction) -> tuple[float, int]:
    """Converts a ``Fraction`` to normalized ``(mantissa, exp2)`` without overflow."""
    if value == 0:
        return 0.0, 0
    num = value.numerator
    den = value.denominator
    shift = abs(num).bit_length() - den.bit_length()
    if shift >= 0:
        mant = float(Fraction(num, den << shift))
    else:
        mant = float(Fraction(num << (-shift), den))
    m_norm, e_norm = math.frexp(mant)
    return m_norm, shift + e_norm


def _exact_dot_fraction(u_vec: np.ndarray, v_vec: np.ndarray) -> Fraction:
    """Computes the exact rational inner product ``u_vec @ v_vec`` for finite float64 arrays."""
    mask = (u_vec != 0.0) & (v_vec != 0.0)
    if not np.any(mask):
        return Fraction(0)
    um, ue = np.frexp(u_vec[mask])
    vm, ve = np.frexp(v_vec[mask])
    prod_e = ue.astype(np.int64) + ve.astype(np.int64)
    min_e = int(prod_e.min())
    total = 0
    for m_u, m_v, shift in zip(um.tolist(), vm.tolist(), (prod_e - min_e).tolist()):
        total += (int(math.ldexp(m_u, 53)) * int(math.ldexp(m_v, 53))) << shift
    if total == 0:
        return Fraction(0)
    exp = min_e - 106
    if exp >= 0:
        return Fraction(total << exp, 1)
    return Fraction(total, 1 << (-exp))


def _scaled_dot(u_vec: np.ndarray, v_vec: np.ndarray) -> tuple[float, int]:
    """Computes ``u_vec @ v_vec`` as ``(mantissa, exp2)`` without overflow or cancellation."""
    mask = (u_vec != 0.0) & (v_vec != 0.0)
    if not np.any(mask):
        return 0.0, 0
    u_nz = u_vec[mask]
    v_nz = v_vec[mask]
    um, ue = np.frexp(u_nz)
    vm, ve = np.frexp(v_nz)
    prod_m = um * vm
    prod_e = ue.astype(np.int64) + ve.astype(np.int64)
    max_e = int(prod_e.max())
    shifts = np.clip(prod_e - max_e, -1075, 0).astype(np.intc)
    shifted = np.ldexp(prod_m, shifts)
    acc = math.fsum(shifted)
    abs_sum = math.fsum(np.abs(shifted))
    if abs(acc) <= 1e-3 * abs_sum:
        return _fraction_to_frexp(_exact_dot_fraction(u_nz, v_nz))
    m_norm, e_norm = math.frexp(acc)
    return m_norm, max_e + e_norm


def _collect_spin_terms(
    g_np: np.ndarray,
    r_np: np.ndarray,
    scale: float,
    bits: int,
) -> tuple[list[tuple[int, int, float, int]], list[tuple[int, float, int]], int | None]:
    """Collects non-constant spin-space quadratic couplings and linear fields with exponents."""
    num_basis = g_np.shape[0]
    scale_m, scale_e = math.frexp(scale)
    denom_m, denom_e = _fraction_to_frexp(Fraction((1 << bits) - 1, 1))
    quad_terms: list[tuple[int, int, float, int]] = []
    lin_terms: list[tuple[int, float, int]] = []
    max_exp: int | None = None

    for row_i in range(num_basis):
        # For bits == 1, diagonal blocks H[i, i] multiply s_i^2 == 1 and are pure constants.
        col_start = row_i if bits >= 2 else row_i + 1
        for row_j in range(col_start, num_basis):
            h_m, h_e = _scaled_dot(g_np[row_i], g_np[row_j])
            if h_m == 0.0:
                continue
            q_m, q_off = math.frexp(-(scale_m * scale_m / denom_m) * h_m)
            q_e = 2 * scale_e - denom_e + h_e + q_off
            quad_terms.append((row_i, row_j, q_m, q_e))
            block_peak = q_e + (2 * bits - 3 if row_i == row_j else 2 * bits - 2)
            max_exp = block_peak if max_exp is None else max(max_exp, block_peak)

        g_m, g_e = _scaled_dot(g_np[row_i], r_np)
        if g_m != 0.0:
            l_m, l_off = math.frexp(-(scale_m * g_m))
            l_e = scale_e + g_e + l_off
            lin_terms.append((row_i, l_m, l_e))
            field_peak = l_e + bits - 1
            max_exp = field_peak if max_exp is None else max(max_exp, field_peak)

    return quad_terms, lin_terms, max_exp


def _build_spin_ising_matrix(
    g_np: np.ndarray,
    r_np: np.ndarray,
    scale: float,
    bits: int,
) -> np.ndarray:
    """Builds a unit-peak spin-space Ising matrix for ``||r + G^T a||^2 / 2``.

    Encoding ``a_k = scale * sum_j 2^j (s_{k,j} s_aux) / (2^bits - 1)``
    cancels the binary offset analytically and removes constant spin diagonals
    ``s_i^2 = 1`` before scaling. Quadratic interactions and linear fields keep
    separate binary exponents until the single final unit-peak normalisation.
    """
    num_basis = g_np.shape[0]
    num_spins = num_basis * bits
    ising_mat = np.zeros((num_spins + 1, num_spins + 1), dtype=np.float64)
    if scale == 0.0 or g_np.size == 0:
        return ising_mat

    quad_terms, lin_terms, max_exp = _collect_spin_terms(g_np, r_np, scale, bits)
    if max_exp is None:
        return ising_mat

    for row_i, row_j, q_m, q_e in quad_terms:
        base_i = row_i * bits
        base_j = row_j * bits
        for bit_i in range(bits):
            bit_start = bit_i + 1 if row_i == row_j else 0
            for bit_j in range(bit_start, bits):
                shift = q_e + bit_i + bit_j - max_exp
                if shift >= -1075:
                    val = math.ldexp(q_m, shift)
                    ising_mat[base_i + bit_i, base_j + bit_j] = val
                    ising_mat[base_j + bit_j, base_i + bit_i] = val

    for row_i, l_m, l_e in lin_terms:
        base_i = row_i * bits
        for bit_i in range(bits):
            shift = l_e + bit_i - max_exp
            if shift >= -1075:
                val = math.ldexp(l_m, shift)
                ising_mat[base_i + bit_i, num_spins] = val
                ising_mat[num_spins, base_i + bit_i] = val

    peak = float(np.abs(ising_mat).max())
    if peak > 0.0:
        ising_mat /= peak
    return ising_mat


def _exact_physical_objective(
    coeffs: np.ndarray,
    exact_hess: list[list[Fraction]],
    exact_grad: list[Fraction],
) -> Fraction:
    """Computes ``a^T (G G^T) a + 2 (G r)^T a`` exactly in rational arithmetic."""
    a_frac = [Fraction(float(val)) for val in coeffs]
    num_basis = len(a_frac)
    total = Fraction(0)
    for row_i in range(num_basis):
        coeff_i = a_frac[row_i]
        if coeff_i == 0:
            continue
        total += coeff_i * (exact_hess[row_i][row_i] * coeff_i + 2 * exact_grad[row_i])
        for row_j in range(row_i + 1, num_basis):
            coeff_j = a_frac[row_j]
            if coeff_j != 0:
                total += 2 * exact_hess[row_i][row_j] * coeff_i * coeff_j
    return total


def _select_best_spin_row(
    spins: np.ndarray,
    ising_mat: np.ndarray,
    g_np: np.ndarray,
    r_np: np.ndarray,
    scale: float,
    bits: int,
) -> np.ndarray:
    """Decodes spin rows to coefficients and selects the best physical candidate."""
    num_basis = g_np.shape[0]
    if scale == 0.0:
        return np.zeros(num_basis, dtype=np.float64)

    sigma = spins[:, :-1] * spins[:, -1:]
    denom = float((1 << bits) - 1)
    bit_weights = np.ldexp(1.0, np.arange(bits, dtype=np.intc))
    unit_coeffs = (sigma.reshape(-1, num_basis, bits) @ bit_weights) / denom

    if spins.shape[0] == 1 or not np.any(ising_mat):
        return scale * unit_coeffs[0]

    ising_scores = np.einsum("bi,ij,bj->b", spins, ising_mat, spins)
    best_score = float(ising_scores.max())
    tol = 1e-7 * max(1.0, float(np.abs(ising_mat).sum()))
    contender_rows = np.flatnonzero(ising_scores >= best_score - tol)

    unique_coeffs: dict[tuple[float, ...], np.ndarray] = {}
    for row_idx in contender_rows:
        cand = scale * unit_coeffs[int(row_idx)]
        key = tuple(cand.tolist())
        if key not in unique_coeffs:
            unique_coeffs[key] = cand

    if len(unique_coeffs) == 1:
        return next(iter(unique_coeffs.values()))

    exact_hess = [
        [
            _exact_dot_fraction(g_np[row_i], g_np[row_j]) if row_j >= row_i else Fraction(0)
            for row_j in range(num_basis)
        ]
        for row_i in range(num_basis)
    ]
    exact_grad = [_exact_dot_fraction(g_np[row_i], r_np) for row_i in range(num_basis)]

    return min(
        unique_coeffs.items(),
        key=lambda item: (_exact_physical_objective(item[1], exact_hess, exact_grad), item[0]),
    )[1]


def _sample_coefficients(g_mat, residual, residual_norm, sampler, config):
    """Chooses the step coefficients ``a`` minimising ``||r + G^T a||^2 / 2`` with the sampler.

    The objective is the linearised residual after the step ``z <- z + V^T a``:

    - ``r = f(z) - z`` is the current residual, flattened to length ``n``;
      the fixed point is where ``r = 0``.
    - ``V`` holds the ``num_basis`` search directions ``v_i`` as rows.
    - ``G`` holds the directional derivatives of the residual as rows,
      ``G[i] = J v_i ~ (r(z + h v_i) - r(z)) / h`` with ``J = df/dz - I``
      the Jacobian of ``r`` and ``h = fd_eps``.

    By first-order Taylor expansion ``r(z + V^T a) ~ r + G^T a``, so
    minimising ``||r + G^T a||^2 / 2`` picks the step that best cancels the
    residual. Expanding gives the quadratic form ``a^T H a / 2 + g^T a + const``
    with ``H = G G^T`` and ``g = G r``.

    Each coefficient is encoded by ``config.coeff_bits`` binary variables on a
    uniform grid over ``[-s, s]``, ``s = coeff_range * residual_norm /
    sqrt(num_basis)``. The problem is assembled directly as a zero-diagonal
    spin-space Ising matrix with an auxiliary spin and unit peak, then passed
    to ``sampler.solve``; returned rows are decoded and the best one kept.

    Args:
        g_mat: Directional derivatives ``G`` of shape ``(num_basis, n)``.
        residual: Flattened residual ``r`` of length ``n``.
        residual_norm: ``||r||``, which scales the coefficient range.
        sampler: Kaiwu SDK optimizer; see ``QDEQ``.
        config: Supplies ``num_basis``, ``coeff_bits`` and ``coeff_range``.

    Returns:
        np.ndarray: Coefficients of length ``num_basis``, or ``None`` if
        ``G``, ``r``, or the grid half-width is non-finite.

    Raises:
        RuntimeError: If ``sampler.solve`` does not return spin rows of the
            Ising matrix size.
    """
    scale = _safe_scale(config.coeff_range, residual_norm, config.num_basis)
    if scale is None:
        return None
    g_np = g_mat.detach().to(dtype=torch.float64, device="cpu").numpy()
    r_np = residual.detach().to(dtype=torch.float64, device="cpu").numpy()
    if not (np.all(np.isfinite(g_np)) and np.all(np.isfinite(r_np))):
        return None

    ising_mat = _build_spin_ising_matrix(g_np, r_np, scale, config.coeff_bits)
    num_spins = config.num_basis * config.coeff_bits

    with kpp_caller_context():
        solution = sampler.solve(ising_mat)
    spins = np.atleast_2d(np.asarray(solution, dtype=np.float64))
    if spins.shape[0] == 0 or spins.shape[1] != num_spins + 1:
        raise RuntimeError(
            f"sampler must return spin rows of length {num_spins + 1}, "
            f"got shape {spins.shape}"
        )
    return _select_best_spin_row(spins, ising_mat, g_np, r_np, scale, config.coeff_bits)


class QDEQ(nn.Module):
    """Deep equilibrium wrapper that turns a weight-tied layer into a fixed-point layer.

    ``layer(z, x)`` must return a tensor shaped like ``z``. ``QDEQ(x)`` finds
    ``z*`` with ``layer(z*, x) = z*`` and returns ``layer(z*, x)``. In training
    mode gradients reach the layer's parameters and ``x`` through the implicit
    function theorem; the solver steps are never backpropagated through.

    ``layer`` must behave identically while solving and during the final
    call. Subclasses can override ``solve_context`` and ``reattach_context``
    to switch state such as dropout or fake quantisation between the two.

    Args:
        layer: Weight-tied layer ``layer(z, x) -> z_next``.

        sampler: Kaiwu SDK optimizer that chooses each forward update, e.g.
            ``SimulatedAnnealingOptimizer`` or a CIM optimizer.
            ``sampler.solve(ising_mat)`` must return spin rows maximising
            ``s^T ising_mat s``. Subclasses that override
            ``solve_fixed_point`` may pass ``None``.

        config: Solver configuration. Defaults to ``QDEQConfig()``.

    Raises:
        ValueError: If ``config.stop_mode`` is not ``"rel"`` or ``"abs"``.
    """

    def __init__(
        self,
        layer: nn.Module,
        sampler: Any,
        config: QDEQConfig | None = None,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.sampler = sampler
        self.config = config or QDEQConfig()
        if self.config.stop_mode not in ("rel", "abs"):
            raise ValueError("stop_mode must be 'rel' or 'abs'")
        self.last_jac_loss = None
        self._last_stats: dict[str, float] = {}

    def forward(self, x: torch.Tensor, z0: torch.Tensor | None = None) -> torch.Tensor:
        """Returns the layer output at its fixed point.

        Args:
            x: Input injected into every layer call.
            z0: Initial guess for the fixed point. Defaults to zeros shaped like ``x``.

        Returns:
            torch.Tensor: ``layer(z*, x)``.
        """
        z0 = torch.zeros_like(x) if z0 is None else z0
        cfg = self.config
        def func(z):
            return self.layer(z, x)

        # 1. Solve for z* without building an autograd graph.
        with self.solve_context(), torch.no_grad():
            z_star, stats = self.solve_fixed_point(func, z0.detach())
        self._last_stats = {f"forward_{key}": value for key, value in stats.items()}
        self.last_jac_loss = None

        # 2. One differentiable layer call at z* connects the output to the
        # layer's parameters and to x.
        with self.reattach_context():
            if not (self.training and torch.is_grad_enabled()):
                return self.layer(z_star, x)
            z_star = z_star.detach().requires_grad_()
            new_z = self.layer(z_star, x)
        if cfg.jac_loss_vecs > 0:
            self.last_jac_loss = self.jacobian_loss(new_z, z_star, cfg.jac_loss_vecs)
        # 3. Replace the one-step gradient with the implicit-function gradient.
        self._attach_implicit_backward(new_z, z_star)
        return new_z

    def _attach_implicit_backward(self, new_z: torch.Tensor, z_star: torch.Tensor) -> None:
        """Replaces the gradient ``g`` reaching ``new_z`` by the solution of ``y = J^T y + g``.

        ``J = d new_z / d z_star``; this is the implicit function theorem
        gradient of Bai et al. (2019), Theorem 1. The linear fixed point is
        solved by Anderson acceleration with ``b_thres`` and ``b_eps``.

        Args:
            new_z: Layer output at the fixed point.
            z_star: Fixed point with ``requires_grad`` set.
        """
        cfg = self.config

        def backward_hook(grad):
            # The solver's vector-Jacobian products start at new_z again.
            handle.remove()

            # y -> J^T y + g, evaluated with one vector-Jacobian product per call.
            def backward_map(y):
                vjp = torch.autograd.grad(new_z, z_star, y, retain_graph=True, allow_unused=True)[0]
                return grad if vjp is None else vjp + grad

            solution, stats = _anderson_solver(
                backward_map, torch.zeros_like(grad), cfg, cfg.b_thres, cfg.b_eps
            )
            self._last_stats.update({f"backward_{key}": value for key, value in stats.items()})
            # Autograd continues from new_z with the solved gradient.
            return solution

        handle = new_z.register_hook(backward_hook)

    def solve_fixed_point(
        self, func: Callable[[torch.Tensor], torch.Tensor], z0: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Finds ``z = func(z)`` with the Ising solver. Override to use another solver.

        Called under ``torch.no_grad()`` and ``solve_context``.

        Args:
            func: Fixed-point map ``z -> layer(z, x)``.
            z0: Initial guess.

        Returns:
            tuple: The fixed point and a dict of statistics, stored with a
            ``forward_`` prefix in ``get_last_stats()``.

        Raises:
            ValueError: If no sampler was given.
        """
        if self.sampler is None:
            raise ValueError("QDEQ requires a sampler to solve the fixed point")
        cfg = self.config
        return _ising_fixed_point_solver(func, z0, self.sampler, cfg, cfg.f_thres, cfg.f_eps)

    def solve_context(self) -> contextlib.AbstractContextManager:
        """Context entered around the fixed-point solve. Override to switch layer state.

        Returns:
            contextlib.AbstractContextManager: A no-op context by default.
        """
        return contextlib.nullcontext()

    def reattach_context(self) -> contextlib.AbstractContextManager:
        """Context entered around the final layer call. Override to switch layer state.

        Returns:
            contextlib.AbstractContextManager: A no-op context by default.
        """
        return contextlib.nullcontext()

    @staticmethod
    def jacobian_loss(new_z: torch.Tensor, z_star: torch.Tensor, vecs: int = 1) -> torch.Tensor:
        """Hutchinson estimate of ``||d new_z / d z_star||_F^2 / z_star.numel()``.

        Args:
            new_z: Layer output at the fixed point.
            z_star: Fixed point with ``requires_grad`` set.
            vecs: Number of random probe vectors.

        Returns:
            torch.Tensor: Differentiable scalar to add to the training loss.
        """
        # E_p ||J^T p||^2 = ||J||_F^2 for standard normal probes p.
        total = 0
        for _ in range(vecs):
            probe = torch.randn_like(z_star)
            vjp = torch.autograd.grad(new_z, z_star, probe, retain_graph=True, create_graph=True)[0]
            total = total + vjp.norm() ** 2
        return total / vecs / z_star.numel()

    def get_last_stats(self) -> dict[str, float]:
        """Returns solver statistics from the last forward and backward pass.

        Returns:
            dict[str, float]: A copy with ``forward_nstep``, ``forward_residual``
            and ``forward_sampler_time`` (seconds); after
            ``backward()`` also ``backward_nstep`` and ``backward_residual``.
        """
        return dict(self._last_stats)
