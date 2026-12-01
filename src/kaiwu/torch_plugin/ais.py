# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Annealed Importance Sampling (AIS) for RBM log-partition and likelihood estimation.

Implements the Salakhutdinov & Murray (ICML 2008) Annealed Importance Sampling
algorithm for ``RestrictedBoltzmannMachine`` along with exact log-partition
enumeration for small models and test-set log-likelihood evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn.functional as F

from .restricted_boltzmann_machine import RestrictedBoltzmannMachine


@dataclass(frozen=True)
class AISResult:
    """Summary of an Annealed Importance Sampling log-partition estimate.

    Attributes:
        log_z: Point estimate of the log partition function ``log Z``.
        log_z_lower: Lower 3-sigma confidence bound in log space.
        log_z_upper: Upper 3-sigma confidence bound in log space.
        log_weights: Per-chain log importance weights of shape ``(num_chains,)``.
        ess: Effective sample size of the importance weights.
    """

    log_z: float
    log_z_lower: float
    log_z_upper: float
    log_weights: torch.Tensor
    ess: float


def free_energy(
    rbm: RestrictedBoltzmannMachine,
    visible: torch.Tensor,
) -> torch.Tensor:
    """Compute the marginal free energy ``F(v)`` of visible configurations.

    For ``E(v, h) = -v^T b_v - h^T b_h - v^T W h`` with ``h in {0, 1}^H``,
    summing out the hidden layer analytically yields::

        F(v) = -v^T b_v - sum_j softplus((v^T W)_j + b_{h,j})

    Args:
        rbm: Trained or initialized ``RestrictedBoltzmannMachine``.
        visible: Binary visible tensor of shape ``(batch_size, num_visible)``.

    Returns:
        Free energy tensor of shape ``(batch_size,)`` in ``float64``.
    """
    v_f64 = visible.to(device=rbm.device, dtype=torch.float64)
    w_f64 = rbm.quadratic_coef.detach().to(device=rbm.device, dtype=torch.float64)
    bv_f64 = rbm.visible_bias.detach().to(device=rbm.device, dtype=torch.float64)
    bh_f64 = rbm.hidden_bias.detach().to(device=rbm.device, dtype=torch.float64)

    visible_term = v_f64 @ bv_f64
    hidden_term = F.softplus(v_f64 @ w_f64 + bh_f64).sum(dim=-1)
    return -(visible_term + hidden_term)


def _enumerate_binary_states(
    num_bits: int,
    start: int,
    end: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate binary vectors for integer indices in ``[start, end)``."""
    indices = torch.arange(start, end, device=device, dtype=torch.int64)
    shifts = torch.arange(num_bits - 1, -1, -1, device=device, dtype=torch.int64)
    return ((indices.unsqueeze(1) >> shifts) & 1).to(dtype=torch.float64)


def exact_log_z(
    rbm: RestrictedBoltzmannMachine,
    max_exact_dim: int = 20,
    chunk_size: int = 4096,
) -> float:
    """Compute the exact log partition function ``log Z`` by marginal enumeration.

    Enumerates whichever layer (visible or hidden) has fewer units and sums out
    the larger layer analytically in chunks.

    Args:
        rbm: Target ``RestrictedBoltzmannMachine``.
        max_exact_dim: Maximum allowed ``min(num_visible, num_hidden)``.
        chunk_size: Number of binary configurations processed per chunk.

    Returns:
        Exact ``log Z`` as a Python float.

    Raises:
        ValueError: If ``min(num_visible, num_hidden) > max_exact_dim`` or
            ``chunk_size <= 0``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    min_dim = min(rbm.num_visible, rbm.num_hidden)
    if min_dim > max_exact_dim:
        raise ValueError(
            f"Exact enumeration requires min(num_visible, num_hidden) <= "
            f"{max_exact_dim}, got {min_dim}."
        )

    device = rbm.device
    w_f64 = rbm.quadratic_coef.detach().to(device=device, dtype=torch.float64)
    bv_f64 = rbm.visible_bias.detach().to(device=device, dtype=torch.float64)
    bh_f64 = rbm.hidden_bias.detach().to(device=device, dtype=torch.float64)

    total_states = 1 << min_dim
    enumerate_hidden = rbm.num_hidden <= rbm.num_visible
    chunk_logsums = []

    with torch.no_grad():
        for start in range(0, total_states, chunk_size):
            end = min(start + chunk_size, total_states)
            states = _enumerate_binary_states(min_dim, start, end, device)
            if enumerate_hidden:
                neg_free = states @ bh_f64 + F.softplus(
                    states @ w_f64.t() + bv_f64
                ).sum(dim=-1)
            else:
                neg_free = states @ bv_f64 + F.softplus(
                    states @ w_f64 + bh_f64
                ).sum(dim=-1)
            chunk_logsums.append(torch.logsumexp(neg_free, dim=0))

    return float(torch.logsumexp(torch.stack(chunk_logsums), dim=0).item())


def _neg_free_energy_at_beta(
    visible: torch.Tensor,
    beta: float,
    w_f64: torch.Tensor,
    bv_f64: torch.Tensor,
    bh_f64: torch.Tensor,
    base_bias: torch.Tensor,
) -> torch.Tensor:
    """Compute ``-F_beta(v)`` for the intermediate AIS distribution."""
    vis_bias = (1.0 - beta) * base_bias + beta * bv_f64
    hid_input = beta * (visible @ w_f64 + bh_f64)
    return visible @ vis_bias + F.softplus(hid_input).sum(dim=-1)


def estimate_log_z_ais(
    rbm: RestrictedBoltzmannMachine,
    num_chains: int = 100,
    num_steps: int = 500,
    betas: Optional[torch.Tensor] = None,
    base_visible_bias: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
) -> AISResult:
    """Estimate ``log Z`` of an RBM using Annealed Importance Sampling (AIS).

    Args:
        rbm: Target ``RestrictedBoltzmannMachine``.
        num_chains: Number of parallel AIS Markov chains.
        num_steps: Number of annealing temperatures (used when ``betas`` is None).
        betas: Optional custom 1-D schedule starting at 0.0 and ending at 1.0.
        base_visible_bias: Optional base visible bias vector ``a_0`` of shape
            ``(num_visible,)``. Defaults to zeros (uniform base distribution).
        seed: Optional random seed for reproducible sampling.

    Returns:
        ``AISResult`` containing point estimate, 3-sigma confidence bounds,
        per-chain log weights, and effective sample size.

    Raises:
        ValueError: If schedule, chain count, or base bias shapes are invalid.
    """
    if num_chains <= 0:
        raise ValueError("num_chains must be a positive integer.")

    device = rbm.device
    if betas is None:
        if num_steps < 2:
            raise ValueError("num_steps must be at least 2.")
        beta_schedule = torch.linspace(0.0, 1.0, steps=num_steps, dtype=torch.float64)
    else:
        beta_schedule = torch.as_tensor(betas, dtype=torch.float64).flatten()
        if beta_schedule.numel() < 2:
            raise ValueError("betas must contain at least 2 temperature points.")
        if not math.isclose(float(beta_schedule[0].item()), 0.0, abs_tol=1e-7):
            raise ValueError("betas must start at 0.0.")
        if not math.isclose(float(beta_schedule[-1].item()), 1.0, abs_tol=1e-7):
            raise ValueError("betas must end at 1.0.")
        if bool(torch.any(beta_schedule[1:] < beta_schedule[:-1])):
            raise ValueError("betas must be monotonically non-decreasing.")

    if base_visible_bias is None:
        base_bias = torch.zeros(rbm.num_visible, device=device, dtype=torch.float64)
    else:
        base_bias = torch.as_tensor(
            base_visible_bias, device=device, dtype=torch.float64
        )
        if base_bias.shape != (rbm.num_visible,):
            raise ValueError(
                f"base_visible_bias must have shape ({rbm.num_visible},), "
                f"got {tuple(base_bias.shape)}."
            )

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    w_f64 = rbm.quadratic_coef.detach().to(device=device, dtype=torch.float64)
    bv_f64 = rbm.visible_bias.detach().to(device=device, dtype=torch.float64)
    bh_f64 = rbm.hidden_bias.detach().to(device=device, dtype=torch.float64)

    with torch.no_grad():
        base_probs = torch.sigmoid(base_bias).unsqueeze(0).expand(num_chains, -1)
        rand_init = torch.rand(
            base_probs.shape,
            generator=generator,
            device=device,
            dtype=torch.float64,
        )
        visible = (rand_init < base_probs).to(dtype=torch.float64)

        log_w = torch.zeros(num_chains, device=device, dtype=torch.float64)
        beta_list = beta_schedule.tolist()
        prev_neg_fe = _neg_free_energy_at_beta(
            visible, beta_list[0], w_f64, bv_f64, bh_f64, base_bias
        )

        last_idx = len(beta_list) - 1
        for idx in range(1, len(beta_list)):
            beta = beta_list[idx]
            curr_neg_fe = _neg_free_energy_at_beta(
                visible, beta, w_f64, bv_f64, bh_f64, base_bias
            )
            log_w += curr_neg_fe - prev_neg_fe

            if idx < last_idx:
                h_prob = torch.sigmoid(beta * (visible @ w_f64 + bh_f64))
                h_rand = torch.rand(
                    h_prob.shape,
                    generator=generator,
                    device=device,
                    dtype=torch.float64,
                )
                hidden = (h_rand < h_prob).to(dtype=torch.float64)

                v_logits = (1.0 - beta) * base_bias + beta * (
                    hidden @ w_f64.t() + bv_f64
                )
                v_prob = torch.sigmoid(v_logits)
                v_rand = torch.rand(
                    v_prob.shape,
                    generator=generator,
                    device=device,
                    dtype=torch.float64,
                )
                visible = (v_rand < v_prob).to(dtype=torch.float64)

                prev_neg_fe = _neg_free_energy_at_beta(
                    visible, beta, w_f64, bv_f64, bh_f64, base_bias
                )

        log_z0 = float(
            F.softplus(base_bias).sum().item() + rbm.num_hidden * math.log(2.0)
        )
        log_mean_w = float(
            (torch.logsumexp(log_w, dim=0) - math.log(num_chains)).item()
        )
        log_z = log_z0 + log_mean_w

        # Compute 3-sigma confidence bounds and ESS in stabilized space
        max_lw = log_w.max()
        scaled_w = torch.exp(log_w - max_lw)
        mean_sw = scaled_w.mean()
        if num_chains > 1:
            se_sw = scaled_w.std(unbiased=True) / math.sqrt(num_chains)
        else:
            se_sw = torch.tensor(0.0, device=device, dtype=torch.float64)

        upper_sw = mean_sw + 3.0 * se_sw
        lower_sw = torch.clamp(mean_sw - 3.0 * se_sw, min=1e-300)
        log_z_upper = float(log_z0 + (max_lw + torch.log(upper_sw)).item())
        log_z_lower = float(log_z0 + (max_lw + torch.log(lower_sw)).item())

        norm_w = scaled_w / scaled_w.sum()
        ess = float((1.0 / torch.sum(norm_w * norm_w)).item())

    return AISResult(
        log_z=log_z,
        log_z_lower=log_z_lower,
        log_z_upper=log_z_upper,
        log_weights=log_w.cpu(),
        ess=ess,
    )


def estimate_log_likelihood(
    rbm: RestrictedBoltzmannMachine,
    visible: torch.Tensor,
    log_z: Optional[float] = None,
    num_chains: int = 100,
    num_steps: int = 500,
    seed: Optional[int] = None,
) -> dict:
    """Estimate per-sample and mean log-likelihood of visible data under an RBM.

    Args:
        rbm: Target ``RestrictedBoltzmannMachine``.
        visible: Binary visible data tensor of shape ``(batch_size, num_visible)``.
        log_z: Optional precomputed ``log Z``. When None, AIS is run automatically.
        num_chains: Number of AIS chains when ``log_z`` is None.
        num_steps: Number of AIS annealing steps when ``log_z`` is None.
        seed: Optional random seed for AIS.

    Returns:
        Dictionary with ``mean_log_likelihood``, ``per_sample_log_likelihood``,
        ``log_z``, and (when AIS is run) ``ais_result``.
    """
    ais_result = None
    if log_z is None:
        ais_result = estimate_log_z_ais(
            rbm,
            num_chains=num_chains,
            num_steps=num_steps,
            seed=seed,
        )
        used_log_z = ais_result.log_z
    else:
        used_log_z = float(log_z)

    with torch.no_grad():
        neg_fe = -free_energy(rbm, visible)
        per_sample_ll = neg_fe - used_log_z
        mean_ll = float(per_sample_ll.mean().item())

    return {
        "mean_log_likelihood": mean_ll,
        "per_sample_log_likelihood": per_sample_ll.cpu(),
        "log_z": used_log_z,
        "ais_result": ais_result,
    }