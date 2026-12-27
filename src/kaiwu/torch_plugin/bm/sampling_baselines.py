# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Baselines and diagnostics for hybrid Boltzmann-machine sampling.

This module complements :mod:`kaiwu.torch_plugin.bm.hybrid_sampling` with the
comparison methods and diagnostics used in the 课题77 study:

* :class:`TrajectoryTempering` -- Parallel Trajectory Tempering (PTT,
  Béreux et al., ICLR 2025).  A ladder of kernels (typically the checkpoints
  of a training trajectory, or a temperature/coupling path) exchanges states
  with the Metropolis swap rule of the PTT paper.
* :class:`LangevinSimulatedBifurcation` -- the LSB sampler of Kubo & Goto
  (arXiv:2512.02323): symplectic Euler updates on the spin energy with a
  sign projection of the positions and a Gaussian re-initialisation of the
  momenta at every iteration.
* :func:`estimate_effective_temperature` -- a conditional-expectation
  matching (CEM) estimator of the inverse temperature of a sample set for any
  binary Boltzmann machine/kernel exposing ``local_fields``.  It maximises
  the conditional (pseudo) log-likelihood of the single-site conditionals,
  matching the empirical conditional expectation to
  ``sigmoid(beta * local_field)``; the estimator is consistent when the
  samples follow a Boltzmann distribution at inverse temperature ``beta``.
"""

from typing import Optional, Sequence, Tuple

import torch

__all__ = [
    "TrajectoryTempering",
    "LangevinSimulatedBifurcation",
    "estimate_effective_temperature",
]


def _dense_symmetric_parameters(model) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return a symmetric zero-diagonal ``(W, b)`` view of a KPP model."""
    quad = model.quadratic_coef.detach().to(torch.float64)
    bias = model.linear_bias.detach().to(torch.float64)
    if hasattr(model, "num_visible") and hasattr(model, "num_hidden"):
        nv = int(model.num_visible)
        nh = int(model.num_hidden)
        if quad.shape == (nv, nh):
            full = torch.zeros(nv + nh, nv + nh, dtype=quad.dtype, device=quad.device)
            full[:nv, nv:] = quad
            full[nv:, :nv] = quad.t()
            return full, bias
    if quad.ndim == 2 and quad.shape[0] == quad.shape[1]:
        upper = torch.triu(quad, diagonal=1)
        return upper + upper.t(), bias
    raise TypeError("unsupported Boltzmann machine layout")


class TrajectoryTempering:
    """Parallel Trajectory Tempering (PTT) over a ladder of kernels.

    Each replica ``k`` targets ``p_k(x) \u221d exp(-E_k(x))`` where ``E_k`` is
    the energy of ``kernels[k]``.  After every ``swap_every`` sweeps adjacent
    replicas propose a swap ``(x_k, x_{k+1}) -> (x_{k+1}, x_k)`` which is
    accepted with probability

    .. math::

        \\min\\big(1, \\exp(E_k(x_k) + E_{k+1}(x_{k+1})
          - E_k(x_{k+1}) - E_{k+1}(x_k))\\big).

    With a temperature ladder ``E_k = \\beta_k E`` this is ordinary parallel
    tempering; with the sequence of parameter checkpoints along a training
    trajectory it is the Parallel Trajectory Tempering of Béreux et al.
    (ICLR 2025).

    Args:
        kernels (Sequence): Kernels exposing ``energy``, ``sweep`` and
            ``num_nodes``.  The last kernel is the target.
        seed (int, optional): Seed of the internal random generator.

    Raises:
        ValueError: If fewer than two kernels are supplied.
    """

    def __init__(self, kernels: Sequence, seed: Optional[int] = None):
        kernels = list(kernels)
        if len(kernels) < 2:
            raise ValueError("TrajectoryTempering needs at least two kernels")
        self.kernels = kernels
        self.num_replicas = len(kernels)
        self.num_nodes = kernels[0].num_nodes
        ref = kernels[0].W
        self.dtype = ref.dtype
        self.device = ref.device
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(int(seed))

    @torch.no_grad()
    def run(
        self,
        initial_states: torch.Tensor,
        num_sweeps: int,
        swap_every: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the tempering dynamics.

        Args:
            initial_states (torch.Tensor): Shape ``(K, B, N)`` with one state
                batch per replica.
            num_sweeps (int): Number of replica sweeps.
            swap_every (int): Attempt adjacent swaps every ``swap_every``
                sweeps.

        Returns:
            tuple: ``(final_states, swap_acceptance)`` where ``final_states``
            has shape ``(K, B, N)`` and ``swap_acceptance`` is a float tensor
            of shape ``(K - 1,)`` with empirical acceptance rates.
        """
        states = initial_states.clone().to(dtype=self.dtype, device=self.device)
        accepts = torch.zeros(self.num_replicas - 1, dtype=torch.float64)
        attempts = 0
        batch = states.shape[1]
        for sweep in range(1, int(num_sweeps) + 1):
            for k, kernel in enumerate(self.kernels):
                states[k] = kernel.sweep(states[k], self.generator)
            if sweep % swap_every == 0:
                for k in range(self.num_replicas - 1):
                    lo = self.kernels[k].energy(states[k])
                    hi = self.kernels[k + 1].energy(states[k + 1])
                    lo_on_hi = self.kernels[k].energy(states[k + 1])
                    hi_on_lo = self.kernels[k + 1].energy(states[k])
                    log_alpha = (lo + hi - lo_on_hi - hi_on_lo).to(torch.float64)
                    u = torch.rand(batch, generator=self.generator, dtype=torch.float64)
                    accept = torch.log(u.clamp_min(1e-300)) < log_alpha
                    if bool(accept.any()):
                        tmp = states[k][accept].clone()
                        states[k][accept] = states[k + 1][accept]
                        states[k + 1][accept] = tmp
                        accepts[k] += float(accept.sum())
                attempts += 1
        if attempts > 0:
            accepts = accepts / (attempts * batch)
        return states, accepts


class LangevinSimulatedBifurcation:
    """Langevin Simulated Bifurcation (LSB) sampler for dense BMs/RBMs.

    Implements the discrete-time dynamics of Kubo & Goto (arXiv:2512.02323):
    with spin variables ``s in {-1, +1}``, position ``x`` and momentum ``y``,
    each iteration performs a symplectic Euler update

    .. math::

        y \\leftarrow y - \\Delta \\nabla_s E(s), \\qquad
        x \\leftarrow s + \\Delta y, \\qquad
        s \\leftarrow \\operatorname{sgn}(x), \\qquad
        y \\leftarrow \\xi, \\; \\xi \\sim \\mathcal{N}(0, \\sigma^2).

    ``sigma`` controls the effective temperature of the generated samples;
    it can be calibrated with :func:`estimate_effective_temperature`.

    Args:
        quadratic_coef (torch.Tensor): Symmetric zero-diagonal coupling
            matrix in the ``{0, 1}`` energy convention
            ``E(x) = -b^T x - 0.5 x^T W x``.
        linear_bias (torch.Tensor): Linear bias ``b``.
        sigma (float): Standard deviation of the momentum noise.
        step_size (float): Integration step ``Delta`` (default ``1.0``).
        num_steps (int): Number of LSB iterations (default ``100``).
        seed (int, optional): Seed of the internal generator.
    """

    def __init__(
        self,
        quadratic_coef: torch.Tensor,
        linear_bias: torch.Tensor,
        sigma: float = 1.0,
        step_size: float = 1.0,
        num_steps: int = 100,
        seed: Optional[int] = None,
    ):
        if quadratic_coef.ndim != 2 or quadratic_coef.shape[0] != quadratic_coef.shape[1]:
            raise ValueError("quadratic_coef must be a square matrix")
        if linear_bias.shape != (quadratic_coef.shape[0],):
            raise ValueError("linear_bias shape mismatch")
        self.W = quadratic_coef
        self.b = linear_bias
        self.num_nodes = quadratic_coef.shape[0]
        self.sigma = float(sigma)
        self.step_size = float(step_size)
        self.num_steps = int(num_steps)
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(int(seed))

    @classmethod
    def from_model(cls, model, sigma: float = 1.0, step_size: float = 1.0,
                   num_steps: int = 100, seed: Optional[int] = None):
        """Build an LSB sampler from a KPP Boltzmann machine or RBM."""
        W, b = _dense_symmetric_parameters(model)
        return cls(W, b, sigma=sigma, step_size=step_size,
                   num_steps=num_steps, seed=seed)

    @classmethod
    def from_bipartite_kernel(cls, kernel, sigma: float = 1.0, step_size: float = 1.0,
                              num_steps: int = 100, seed: Optional[int] = None):
        """Build an LSB sampler for a ``SparseBipartiteGibbsKernel``.

        The per-iteration cost is ``O(|E|)``, so this variant scales to
        ten-thousand-variable sparse models.
        """
        obj = cls.__new__(cls)
        obj.W = kernel.edge_weight
        obj.b = kernel.b
        obj.num_nodes = kernel.num_nodes
        obj.sigma = float(sigma)
        obj.step_size = float(step_size)
        obj.num_steps = int(num_steps)
        obj.generator = torch.Generator(device="cpu")
        if seed is not None:
            obj.generator.manual_seed(int(seed))
        obj._sparse = (
            kernel.num_a,
            kernel.num_b,
            kernel.edge_a,
            kernel.edge_b,
            kernel.edge_weight,
        )
        return obj

    @torch.no_grad()
    def sample(self, num_samples: int) -> torch.Tensor:
        """Draw ``num_samples`` bit configurations of shape ``(num_samples, N)``."""
        dtype = self.W.dtype
        device = self.W.device
        batch = int(num_samples)
        spins = torch.randint(
            0, 2, (batch, self.num_nodes), generator=self.generator
        ).to(dtype=dtype, device=device) * 2.0 - 1.0
        momenta = torch.randn(
            (batch, self.num_nodes), generator=self.generator, dtype=dtype
        ).to(device) * self.sigma
        delta = self.step_size
        sparse = getattr(self, "_sparse", None)
        if sparse is not None:
            n_a, n_b, edge_a, edge_b, edge_w = sparse
            edge_w = edge_w.to(dtype=dtype, device=device)
            b_a = self.b[:n_a].to(dtype=dtype, device=device)
            b_b = self.b[n_a:].to(dtype=dtype, device=device)
        for _ in range(self.num_steps):
            # binary local field b + W x with x = (s + 1) / 2, spin field = half
            x_bin = 0.5 * (spins + 1.0)
            if sparse is None:
                field_spin = 0.5 * (self.b.to(dtype=dtype) + x_bin @ self.W.to(dtype=dtype))
            else:
                fa = torch.zeros(batch, n_a, dtype=dtype, device=device)
                fa.index_add_(1, edge_a, x_bin[:, n_a + edge_b] * edge_w)
                fb = torch.zeros(batch, n_b, dtype=dtype, device=device)
                fb.index_add_(1, edge_b, x_bin[:, edge_a] * edge_w)
                field_spin = 0.5 * torch.cat([fa + b_a, fb + b_b], dim=-1)
            momenta = momenta + field_spin * delta
            position = spins + momenta * delta
            spins = torch.where(position >= 0, torch.ones_like(spins), -torch.ones_like(spins))
            noise = torch.randn(
                (batch, self.num_nodes), generator=self.generator, dtype=dtype
            )
            momenta = noise.to(device) * self.sigma
        return ((spins + 1.0) * 0.5).to(dtype=dtype)


@torch.no_grad()
def estimate_effective_temperature(
    states: torch.Tensor,
    kernel,
    beta_init: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> Tuple[float, float]:
    """Estimate the effective inverse temperature of samples (CEM-style).

    The single-site conditional of every binary Boltzmann machine is
    ``P(x_i = 1 | x_{-i}) = sigmoid(beta * a_i)`` where
    ``a_i = b_i + sum_j W_ij x_j``.  Given samples we maximise the conditional
    log-likelihood

    .. math::

        \\ell(\\beta) = \\sum_{n,i} \\big[x_{n,i} \\log \\sigma(\\beta a_{n,i})
        + (1 - x_{n,i}) \\log \\sigma(-\\beta a_{n,i})\\big]

    over ``beta > 0`` by Newton iterations.  This matches the empirical
    conditional expectation to the model one (the CEM principle of Kubo &
    Goto) and reduces to conditional logistic regression with a single
    parameter.

    Args:
        states (torch.Tensor): Samples of shape ``(B, N)`` in ``{0, 1}``.
        kernel: Kernel exposing ``local_fields(states)``.
        beta_init (float): Starting value of the Newton solver.
        max_iter (int): Maximum number of Newton iterations.
        tol (float): Convergence tolerance on the gradient.

    Returns:
        tuple: ``(beta_eff, beta_stderr)`` where ``beta_stderr`` is the
        asymptotic standard error from the observed Fisher information.
    """
    fields = kernel.local_fields(states).to(torch.float64).reshape(-1)
    target = states.to(torch.float64).reshape(-1)
    beta = float(beta_init)
    for _ in range(int(max_iter)):
        z = beta * fields
        prob = torch.sigmoid(z)
        grad = (fields * (target - prob)).sum()
        info = (fields * fields * prob * (1.0 - prob)).sum()
        if float(info) <= 0.0:
            break
        step = float(grad / info)
        beta_new = max(beta + step, 1e-6)
        if abs(beta_new - beta) < tol or abs(float(grad)) < tol:
            beta = beta_new
            break
        beta = beta_new
    z = beta * fields
    prob = torch.sigmoid(z)
    info = float((fields * fields * prob * (1.0 - prob)).sum())
    stderr = (1.0 / info) ** 0.5 if info > 0 else float("nan")
    return beta, stderr
