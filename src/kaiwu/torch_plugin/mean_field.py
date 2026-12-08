# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Naive Mean-Field and Thouless-Anderson-Palmer (TAP) variational inference.

Provides deterministic damped fixed-point solvers for marginal expectations,
variational lower bounds (NMF) and second-order Onsager-corrected estimates
(TAP) of ``log Z``, plus a deterministic TAP training objective for
``RestrictedBoltzmannMachine``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .restricted_boltzmann_machine import RestrictedBoltzmannMachine


@dataclass(frozen=True)
class MeanFieldResult:
    """Output of a Mean-Field or TAP fixed-point variational solver.

    Attributes:
        m_visible: Estimated visible marginal probabilities of shape ``(V,)``.
        m_hidden: Estimated hidden marginal probabilities of shape ``(H,)``.
        log_z: Variational ``log Z`` estimate (strict lower bound for NMF;
            2nd-order Onsager-corrected estimate for TAP).
        residual: Final max-abs fixed-point residual ``max(|dm_v|, |dm_h|)``.
        num_iters: Number of iterations executed.
        converged: Whether ``residual <= tol`` was reached.
    """

    m_visible: torch.Tensor
    m_hidden: torch.Tensor
    log_z: float
    residual: float
    num_iters: int
    converged: bool


def _binary_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute elementwise binary Shannon entropy ``-p log p - (1-p) log(1-p)``."""
    p = torch.clamp(probs, min=eps, max=1.0 - eps)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))


def _validate_solver_args(
    max_iters: int,
    damping: float,
    tol: float,
) -> None:
    if max_iters <= 0:
        raise ValueError("max_iters must be a positive integer.")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0.0, 1.0].")
    if tol <= 0.0:
        raise ValueError("tol must be strictly positive.")


def _init_visible_marginals(
    rbm: RestrictedBoltzmannMachine,
    init_visible: Optional[torch.Tensor],
) -> torch.Tensor:
    device = rbm.device
    if init_visible is None:
        return torch.sigmoid(
            rbm.visible_bias.detach().to(device=device, dtype=torch.float64)
        )
    mv = torch.as_tensor(init_visible, device=device, dtype=torch.float64).flatten()
    if mv.shape != (rbm.num_visible,):
        raise ValueError(
            f"init_visible must have shape ({rbm.num_visible},), got {tuple(mv.shape)}."
        )
    return torch.clamp(mv, min=1e-6, max=1.0 - 1e-6)


def naive_mean_field(
    rbm: RestrictedBoltzmannMachine,
    max_iters: int = 200,
    damping: float = 0.5,
    tol: float = 1e-7,
    init_visible: Optional[torch.Tensor] = None,
) -> MeanFieldResult:
    """Run Naive Mean-Field (NMF) variational inference on an RBM.

    Maximizes the factorized Gibbs variational lower bound::

        log Z_MF(m_v, m_h) = m_v^T b_v + m_h^T b_h + m_v^T W m_h
                             + H(m_v) + H(m_h) <= log Z

    Args:
        rbm: Target ``RestrictedBoltzmannMachine``.
        max_iters: Maximum number of damped fixed-point iterations.
        damping: Step size in ``(0, 1]`` for blending new and previous marginals.
        tol: Convergence tolerance on max-abs marginal change.
        init_visible: Optional initial visible marginals of shape ``(num_visible,)``.

    Returns:
        ``MeanFieldResult`` containing converged marginals and lower bound ``log Z``.
    """
    _validate_solver_args(max_iters, damping, tol)
    device = rbm.device
    w = rbm.quadratic_coef.detach().to(device=device, dtype=torch.float64)
    bv = rbm.visible_bias.detach().to(device=device, dtype=torch.float64)
    bh = rbm.hidden_bias.detach().to(device=device, dtype=torch.float64)

    with torch.no_grad():
        mv = _init_visible_marginals(rbm, init_visible)
        mh = torch.sigmoid(mv @ w + bh)

        residual = float("inf")
        converged = False
        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            mv_new = torch.sigmoid(mh @ w.t() + bv)
            mv_upd = (1.0 - damping) * mv + damping * mv_new

            mh_new = torch.sigmoid(mv_upd @ w + bh)
            mh_upd = (1.0 - damping) * mh + damping * mh_new

            residual = float(
                max(
                    torch.max(torch.abs(mv_upd - mv)).item(),
                    torch.max(torch.abs(mh_upd - mh)).item(),
                )
            )
            mv, mh = mv_upd, mh_upd
            if residual <= tol:
                converged = True
                break

        log_z_mf = float(
            (
                mv @ bv
                + mh @ bh
                + mv @ w @ mh
                + _binary_entropy(mv).sum()
                + _binary_entropy(mh).sum()
            ).item()
        )

    return MeanFieldResult(
        m_visible=mv.cpu(),
        m_hidden=mh.cpu(),
        log_z=log_z_mf,
        residual=residual,
        num_iters=iters,
        converged=converged,
    )


def tap_inference(
    rbm: RestrictedBoltzmannMachine,
    max_iters: int = 200,
    damping: float = 0.5,
    tol: float = 1e-7,
    init_visible: Optional[torch.Tensor] = None,
) -> MeanFieldResult:
    """Run 2nd-order Thouless-Anderson-Palmer (TAP) inference on an RBM.

    Augments Naive Mean-Field with the Onsager reaction term::

        log Z_TAP = log Z_MF + 0.5 * sum_{i,j} W_{ij}^2 v_i(1 - v_i) h_j(1 - h_j)

    and solves the corresponding TAP stationarity equations via damped
    fixed-point iteration.

    Args:
        rbm: Target ``RestrictedBoltzmannMachine``.
        max_iters: Maximum number of damped fixed-point iterations.
        damping: Step size in ``(0, 1]`` for blending new and previous marginals.
        tol: Convergence tolerance on max-abs marginal change.
        init_visible: Optional initial visible marginals of shape ``(num_visible,)``.

    Returns:
        ``MeanFieldResult`` containing TAP marginals and ``log Z_TAP`` estimate.
    """
    _validate_solver_args(max_iters, damping, tol)
    device = rbm.device
    w = rbm.quadratic_coef.detach().to(device=device, dtype=torch.float64)
    w_sq = w * w
    bv = rbm.visible_bias.detach().to(device=device, dtype=torch.float64)
    bh = rbm.hidden_bias.detach().to(device=device, dtype=torch.float64)

    with torch.no_grad():
        mv = _init_visible_marginals(rbm, init_visible)
        mh = torch.sigmoid(mv @ w + bh)

        residual = float("inf")
        converged = False
        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            var_h = mh * (1.0 - mh)
            onsager_v = 0.5 * (1.0 - 2.0 * mv) * (var_h @ w_sq.t())
            mv_new = torch.sigmoid(mh @ w.t() + bv + onsager_v)
            mv_upd = (1.0 - damping) * mv + damping * mv_new

            var_v = mv_upd * (1.0 - mv_upd)
            onsager_h = 0.5 * (1.0 - 2.0 * mh) * (var_v @ w_sq)
            mh_new = torch.sigmoid(mv_upd @ w + bh + onsager_h)
            mh_upd = (1.0 - damping) * mh + damping * mh_new

            residual = float(
                max(
                    torch.max(torch.abs(mv_upd - mv)).item(),
                    torch.max(torch.abs(mh_upd - mh)).item(),
                )
            )
            mv, mh = mv_upd, mh_upd
            if residual <= tol:
                converged = True
                break

        var_v = mv * (1.0 - mv)
        var_h = mh * (1.0 - mh)
        onsager_energy = 0.5 * (var_v @ w_sq @ var_h)
        log_z_tap = float(
            (
                mv @ bv
                + mh @ bh
                + mv @ w @ mh
                + onsager_energy
                + _binary_entropy(mv).sum()
                + _binary_entropy(mh).sum()
            ).item()
        )

    return MeanFieldResult(
        m_visible=mv.cpu(),
        m_hidden=mh.cpu(),
        log_z=log_z_tap,
        residual=residual,
        num_iters=iters,
        converged=converged,
    )


def tap_loss(
    rbm: RestrictedBoltzmannMachine,
    visible_batch: torch.Tensor,
    max_iters: int = 50,
    damping: float = 0.5,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Deterministic TAP variational surrogate loss for training an RBM.

    Computes ``mean(F(v_data)) + log Z_TAP(theta; m_v*, m_h*)`` with the TAP
    fixed-point marginals ``(m_v*, m_h*)`` detached (envelope theorem), giving
    an analytical, zero-variance gradient estimate of the negative log-likelihood.
    """
    v = visible_batch.to(device=rbm.device, dtype=rbm.quadratic_coef.dtype)
    pos_free_energy = -(
        v @ rbm.visible_bias
        + F.softplus(v @ rbm.quadratic_coef + rbm.hidden_bias).sum(dim=-1)
    ).mean()

    res = tap_inference(rbm, max_iters=max_iters, damping=damping, tol=tol)
    mv = res.m_visible.to(device=rbm.device, dtype=rbm.quadratic_coef.dtype)
    mh = res.m_hidden.to(device=rbm.device, dtype=rbm.quadratic_coef.dtype)

    var_v = mv * (1.0 - mv)
    var_h = mh * (1.0 - mh)
    w = rbm.quadratic_coef
    log_z_surrogate = (
        mv @ rbm.visible_bias
        + mh @ rbm.hidden_bias
        + mv @ w @ mh
        + 0.5 * (var_v @ (w * w) @ var_h)
    )
    return pos_free_energy + log_z_surrogate