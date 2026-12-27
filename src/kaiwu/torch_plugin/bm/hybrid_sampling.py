# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Hybrid sampling utilities for binary Boltzmann machines.

The module implements the elementary pieces of a *fast global proposal +
exactly debiased coupled MCMC* sampling framework for Boltzmann / Ising
models:

* :class:`DenseBitGibbsKernel` and :class:`RBMBitGibbsKernel` are batched
  heat-bath kernels for general Boltzmann machines and bipartite RBMs.  Each
  kernel also exposes a gamma-coupled (common-random-number) sweep (common random numbers)
  that is a maximal coupling of the one-site or block heat-bath updates.
* :func:`coupled_unbiased_estimate` implements the time-shifted,
  common-random-number unbiased MCMC estimator ("meeting-time correction").
  Two independent chains :math:`(X_t)` and :math:`(Y_t)` are both started
  from the *same* arbitrary proposal distribution :math:`\\mu` (for example
  the output distribution of an approximate SPQC/LSB sampler).  The chains
  are driven by a faithful coupling and the estimator stops when the pair
  :math:`(X_t, Y_{t-1})` meets at :math:`\\tau = \\inf\\{t \\ge 1: X_t =
  Y_{t-1}\\}`:

  .. math::

      H = f(X_0) + \\sum_{t=1}^{\\tau-1} \\big(f(X_t) - f(Y_{t-1})\\big).

  Whenever :math:`X_0` and :math:`Y_0` are independent draws from a common
  distribution :math:`\\mu`, :math:`H` is exactly unbiased for
  :math:`\\mathbb{E}_{\\pi}[f]` for *every* statistic ``f`` and *every*
  :math:`\\mu` (including point masses and arbitrary approximate samplers).
  The proposal therefore does not need to be a Boltzmann sampler: it only
  changes the meeting time :math:`\\tau` and the variance of :math:`H`.
  Using two different marginals for :math:`X_0` and :math:`Y_0` breaks the
  unbiasedness and is not allowed.
* :func:`proposal_states_from_solver` turns a black-box Ising solver exposing
  ``model.sample(sampler)`` (for example ``kaiwu.cim.CIMOptimizer`` running
  on a special-purpose quantum computer) into candidate bit states.
* :class:`ParallelTempering` provides a temperature-ladder tempering
  baseline for comparison.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import torch

__all__ = [
    "DenseBitGibbsKernel",
    "RBMBitGibbsKernel",
    "SparseBipartiteGibbsKernel",
    "as_gibbs_kernel",
    "UnbiasedEstimate",
    "coupled_unbiased_estimate",
    "gibbs_sample",
    "proposal_states_from_solver",
    "ParallelTempering",
]


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


class DenseBitGibbsKernel:
    """Single-site heat-bath kernel for a dense binary Boltzmann machine.

    The energy of a state ``x`` in ``{0, 1}^N`` is

    .. math:: E(x) = -b^\\top x - \\tfrac12 x^\\top W x,

    where ``W`` is a symmetric matrix with zero diagonal and ``beta`` is the
    inverse temperature.  The conditional probability of ``x_i = 1`` given
    the other units is ``sigmoid(beta * (b_i + (W x)_i))``.

    Args:
        quadratic_coef (torch.Tensor): Symmetric ``(N, N)`` coupling matrix
            with zero diagonal.
        linear_bias (torch.Tensor): ``(N,)`` linear bias vector.
        beta (float): Inverse temperature (default ``1.0``).

    Raises:
        ValueError: If the shapes of the parameters are inconsistent.
    """

    def __init__(
        self,
        quadratic_coef: torch.Tensor,
        linear_bias: torch.Tensor,
        beta: float = 1.0,
    ):
        if quadratic_coef.ndim != 2 or quadratic_coef.shape[0] != quadratic_coef.shape[1]:
            raise ValueError("quadratic_coef must be a square (N, N) matrix")
        if linear_bias.ndim != 1 or linear_bias.shape[0] != quadratic_coef.shape[0]:
            raise ValueError("linear_bias must have shape (N,)")
        self.num_nodes = quadratic_coef.shape[0]
        self.beta = float(beta)
        self.W = quadratic_coef
        self.b = linear_bias

    def energy(self, states: torch.Tensor) -> torch.Tensor:
        """Compute the (unscaled) energy of a batch of bit states."""
        x = states.to(dtype=self.W.dtype, device=self.W.device)
        return -(x * self.b).sum(dim=-1) - 0.5 * ((x @ self.W) * x).sum(dim=-1)

    def local_fields(self, states: torch.Tensor) -> torch.Tensor:
        """Return the local fields ``b + W x`` of shape ``(B, N)``."""
        x = states.to(dtype=self.W.dtype, device=self.W.device)
        return x @ self.W + self.b

    def sweep(
        self,
        states: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Apply one full sequential heat-bath sweep (in-place on a copy)."""
        x = states.clone().to(dtype=self.W.dtype, device=self.W.device)
        order = torch.randperm(self.num_nodes, generator=generator).tolist()
        field = x @ self.W
        batch = x.shape[0]
        for i in order:
            prob = _sigmoid(self.beta * (self.b[i] + field[:, i]))
            uniform = torch.rand(batch, generator=generator, dtype=x.dtype, device=x.device)
            new_xi = (uniform < prob).to(x.dtype)
            delta = new_xi - x[:, i]
            if torch.any(delta != 0):
                field = field + delta.unsqueeze(1) * self.W[i].unsqueeze(0)
            x[:, i] = new_xi
        return x

    def coupled_sweep(
        self,
        states_x: torch.Tensor,
        states_y: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply a maximal common-random-number coupling of two sweeps.

        Both chains use the same site order and the same uniform variable at
        every site.  For Bernoulli distributions the common-uniform coupling
        is the maximal coupling, and once the two states coincide they stay
        identical (faithful coupling).
        """
        x = states_x.clone().to(dtype=self.W.dtype, device=self.W.device)
        y = states_y.clone().to(dtype=self.W.dtype, device=self.W.device)
        order = torch.randperm(self.num_nodes, generator=generator).tolist()
        field_x = x @ self.W
        field_y = y @ self.W
        batch = x.shape[0]
        for i in order:
            prob_x = _sigmoid(self.beta * (self.b[i] + field_x[:, i]))
            prob_y = _sigmoid(self.beta * (self.b[i] + field_y[:, i]))
            uniform = torch.rand(batch, generator=generator, dtype=x.dtype, device=x.device)
            new_xi = (uniform < prob_x).to(x.dtype)
            new_yi = (uniform < prob_y).to(y.dtype)
            delta_x = new_xi - x[:, i]
            delta_y = new_yi - y[:, i]
            if torch.any(delta_x != 0):
                field_x = field_x + delta_x.unsqueeze(1) * self.W[i].unsqueeze(0)
            if torch.any(delta_y != 0):
                field_y = field_y + delta_y.unsqueeze(1) * self.W[i].unsqueeze(0)
            x[:, i] = new_xi
            y[:, i] = new_yi
        return x, y


class RBMBitGibbsKernel:
    """Block heat-bath kernel for a bipartite RBM.

    The energy of a state ``x = [v, h]`` is

    .. math:: E(v, h) = -v^\\top b_v - h^\\top b_h - v^\\top W h.

    A sweep updates all hidden units given the visible units and then all
    visible units given the hidden units.  The coupled sweep uses the same
    uniforms for both chains in each block, which is the maximal coupling of
    the block Bernoulli conditionals.

    Args:
        weight (torch.Tensor): ``(num_visible, num_hidden)`` coupling matrix.
        visible_bias (torch.Tensor): ``(num_visible,)`` visible bias.
        hidden_bias (torch.Tensor): ``(num_hidden,)`` hidden bias.
        beta (float): Inverse temperature (default ``1.0``).

    Raises:
        ValueError: If the shapes of the parameters are inconsistent.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        visible_bias: torch.Tensor,
        hidden_bias: torch.Tensor,
        beta: float = 1.0,
    ):
        if weight.ndim != 2:
            raise ValueError("weight must have shape (num_visible, num_hidden)")
        num_visible, num_hidden = weight.shape
        if visible_bias.shape != (num_visible,) or hidden_bias.shape != (num_hidden,):
            raise ValueError("bias shapes are inconsistent with weight")
        self.num_visible = num_visible
        self.num_hidden = num_hidden
        self.num_nodes = num_visible + num_hidden
        self.beta = float(beta)
        self.W = weight
        self.bv = visible_bias
        self.bh = hidden_bias

    def energy(self, states: torch.Tensor) -> torch.Tensor:
        """Compute the (unscaled) energy of a batch of bit states ``[v, h]``."""
        x = states.to(dtype=self.W.dtype, device=self.W.device)
        v = x[:, : self.num_visible]
        h = x[:, self.num_visible :]
        return (
            -(v * self.bv).sum(dim=-1)
            - (h * self.bh).sum(dim=-1)
            - ((v @ self.W) * h).sum(dim=-1)
        )

    def local_fields(self, states: torch.Tensor) -> torch.Tensor:
        """Return the local fields ``[b_v + h W^T, b_h + v W]`` of shape ``(B, N)``."""
        x = states.to(dtype=self.W.dtype, device=self.W.device)
        v = x[:, : self.num_visible]
        h = x[:, self.num_visible :]
        field_v = self.bv + h @ self.W.t()
        field_h = self.bh + v @ self.W
        return torch.cat([field_v, field_h], dim=-1)

    def _visible_update(
        self, h: torch.Tensor, generator: Optional[torch.Generator]
    ) -> torch.Tensor:
        prob = _sigmoid(self.beta * (h @ self.W.t() + self.bv))
        uniform = torch.rand(h.shape[0], self.num_visible, generator=generator,
                             dtype=self.W.dtype, device=h.device)
        return (uniform < prob).to(self.W.dtype)

    def _hidden_update(
        self, v: torch.Tensor, generator: Optional[torch.Generator]
    ) -> torch.Tensor:
        prob = _sigmoid(self.beta * (v @ self.W + self.bh))
        uniform = torch.rand(v.shape[0], self.num_hidden, generator=generator,
                             dtype=self.W.dtype, device=v.device)
        return (uniform < prob).to(self.W.dtype)

    def sweep(
        self,
        states: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Apply one block Gibbs sweep (hidden then visible)."""
        x = states.clone().to(dtype=self.W.dtype, device=self.W.device)
        v = x[:, : self.num_visible]
        x[:, self.num_visible :] = self._hidden_update(v, generator)
        x[:, : self.num_visible] = self._visible_update(x[:, self.num_visible :], generator)
        return x

    def coupled_sweep(
        self,
        states_x: torch.Tensor,
        states_y: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply a maximal common-random-number coupling of two block sweeps."""
        x = states_x.clone().to(dtype=self.W.dtype, device=self.W.device)
        y = states_y.clone().to(dtype=self.W.dtype, device=self.W.device)
        nv = self.num_visible

        prob_hx = _sigmoid(self.beta * (x[:, :nv] @ self.W + self.bh))
        prob_hy = _sigmoid(self.beta * (y[:, :nv] @ self.W + self.bh))
        uniform_h = torch.rand(x.shape[0], self.num_hidden, generator=generator,
                               dtype=self.W.dtype, device=x.device)
        x[:, nv:] = (uniform_h < prob_hx).to(self.W.dtype)
        y[:, nv:] = (uniform_h < prob_hy).to(self.W.dtype)

        prob_vx = _sigmoid(self.beta * (x[:, nv:] @ self.W.t() + self.bv))
        prob_vy = _sigmoid(self.beta * (y[:, nv:] @ self.W.t() + self.bv))
        uniform_v = torch.rand(x.shape[0], nv, generator=generator,
                               dtype=self.W.dtype, device=x.device)
        x[:, :nv] = (uniform_v < prob_vx).to(self.W.dtype)
        y[:, :nv] = (uniform_v < prob_vy).to(self.W.dtype)
        return x, y


class SparseBipartiteGibbsKernel:
    """Block heat-bath kernel for sparse bipartite binary Boltzmann machines.

    The ``N = n_a + n_b`` nodes are split into two disjoint sets ``A``
    (nodes ``0 .. n_a - 1``) and ``B`` (nodes ``n_a .. N - 1``).  Interactions
    only exist between ``A`` and ``B``, given as an edge list
    ``(edge_a, edge_b, edge_weight)`` with ``edge_a`` in ``[0, n_a)`` and
    ``edge_b`` in ``[0, n_b)``.  The energy is

    .. math:: E(x) = -b^\\top x - \\sum_e w_e x_{a_e} x_{n_a + b_e}.

    One sweep updates all ``A`` units in parallel given ``B`` and then all
    ``B`` units in parallel given ``A``.  Because the per-sweep cost is
    ``O(|E|)`` instead of ``O(N^2)``, this kernel scales to tens of thousands
    of binary variables on a single CPU.  The coupled sweep uses common
    uniforms for both chains, which is again a maximal coupling of the block
    conditionals and is faithful.

    Args:
        num_a (int): Number of nodes in part ``A``.
        num_b (int): Number of nodes in part ``B``.
        edge_a (torch.Tensor): Long tensor of ``A`` endpoints in ``[0, n_a)``.
        edge_b (torch.Tensor): Long tensor of ``B`` endpoints in ``[0, n_b)``.
        edge_weight (torch.Tensor): Float tensor of edge couplings.
        linear_bias (torch.Tensor): ``(N,)`` linear bias vector.
        beta (float): Inverse temperature (default ``1.0``).

    Raises:
        ValueError: If edge indices or bias shapes are inconsistent.
    """

    def __init__(
        self,
        num_a: int,
        num_b: int,
        edge_a: torch.Tensor,
        edge_b: torch.Tensor,
        edge_weight: torch.Tensor,
        linear_bias: torch.Tensor,
        beta: float = 1.0,
    ):
        edge_a = torch.as_tensor(edge_a, dtype=torch.long)
        edge_b = torch.as_tensor(edge_b, dtype=torch.long)
        edge_weight = torch.as_tensor(edge_weight)
        if edge_a.ndim != 1 or edge_a.shape != edge_b.shape or edge_a.shape != edge_weight.shape:
            raise ValueError("edge_a, edge_b and edge_weight must be 1-D with equal length")
        if edge_a.numel() and (
            int(edge_a.min()) < 0
            or int(edge_a.max()) >= int(num_a)
            or int(edge_b.min()) < 0
            or int(edge_b.max()) >= int(num_b)
        ):
            raise ValueError("edge endpoints are out of range")
        if linear_bias.shape != (int(num_a) + int(num_b),):
            raise ValueError("linear_bias must have shape (num_a + num_b,)")
        self.num_a = int(num_a)
        self.num_b = int(num_b)
        self.num_nodes = self.num_a + self.num_b
        self.beta = float(beta)
        self.edge_a = edge_a
        self.edge_b = edge_b
        self.edge_weight = edge_weight
        # ``W`` exposes dtype/device to the shared estimators.
        self.W = edge_weight
        self.b = linear_bias

    def energy(self, states: torch.Tensor) -> torch.Tensor:
        """Compute the (unscaled) energy of a batch of bit states."""
        x = states.to(dtype=self.edge_weight.dtype, device=self.edge_weight.device)
        xa = x[:, : self.num_a]
        xb = x[:, self.num_a :]
        pair = xa[:, self.edge_a] * xb[:, self.edge_b]
        return -(x * self.b).sum(dim=-1) - (pair * self.edge_weight).sum(dim=-1)

    def _field_a(self, xb: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(
            xb.shape[0], self.num_a, dtype=xb.dtype, device=xb.device
        )
        out.index_add_(1, self.edge_a, (xb[:, self.edge_b] * self.edge_weight).to(xb.dtype))
        return out + self.b[: self.num_a].to(xb.dtype)

    def _field_b(self, xa: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(
            xa.shape[0], self.num_b, dtype=xa.dtype, device=xa.device
        )
        out.index_add_(1, self.edge_b, (xa[:, self.edge_a] * self.edge_weight).to(xa.dtype))
        return out + self.b[self.num_a :].to(xa.dtype)

    def local_fields(self, states: torch.Tensor) -> torch.Tensor:
        """Return the local fields ``b + W x`` of shape ``(B, N)``."""
        x = states.to(dtype=self.edge_weight.dtype, device=self.edge_weight.device)
        fa = self._field_a(x[:, self.num_a :])
        fb = self._field_b(x[:, : self.num_a])
        return torch.cat([fa, fb], dim=-1)

    def sweep(
        self,
        states: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Apply one bipartite block Gibbs sweep (``A`` then ``B``)."""
        x = states.clone().to(dtype=self.edge_weight.dtype, device=self.edge_weight.device)
        batch = x.shape[0]
        fa = self._field_a(x[:, self.num_a :])
        ua = torch.rand(batch, self.num_a, generator=generator, dtype=x.dtype, device=x.device)
        x[:, : self.num_a] = (ua < _sigmoid(self.beta * fa)).to(x.dtype)
        fb = self._field_b(x[:, : self.num_a])
        ub = torch.rand(batch, self.num_b, generator=generator, dtype=x.dtype, device=x.device)
        x[:, self.num_a :] = (ub < _sigmoid(self.beta * fb)).to(x.dtype)
        return x

    def coupled_sweep(
        self,
        states_x: torch.Tensor,
        states_y: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply a common-random-number coupling of two block Gibbs sweeps."""
        x = states_x.clone().to(dtype=self.edge_weight.dtype, device=self.edge_weight.device)
        y = states_y.clone().to(dtype=self.edge_weight.dtype, device=self.edge_weight.device)
        batch = x.shape[0]
        fax = self._field_a(x[:, self.num_a :])
        fay = self._field_a(y[:, self.num_a :])
        ua = torch.rand(batch, self.num_a, generator=generator, dtype=x.dtype, device=x.device)
        x[:, : self.num_a] = (ua < _sigmoid(self.beta * fax)).to(x.dtype)
        y[:, : self.num_a] = (ua < _sigmoid(self.beta * fay)).to(y.dtype)
        fbx = self._field_b(x[:, : self.num_a])
        fby = self._field_b(y[:, : self.num_a])
        ub = torch.rand(batch, self.num_b, generator=generator, dtype=x.dtype, device=x.device)
        x[:, self.num_a :] = (ub < _sigmoid(self.beta * fbx)).to(x.dtype)
        y[:, self.num_a :] = (ub < _sigmoid(self.beta * fby)).to(y.dtype)
        return x, y


def as_gibbs_kernel(model, beta: float = 1.0):
    """Build a Gibbs kernel from a KPP Boltzmann machine module.

    Works with :class:`~kaiwu.torch_plugin.RestrictedBoltzmannMachine`
    (block kernel) and :class:`~kaiwu.torch_plugin.BoltzmannMachine`
    (single-site kernel).  The function only relies on the public
    ``quadratic_coef`` / ``linear_bias`` parameters and does not mutate the
    model.

    Args:
        model: A ``RestrictedBoltzmannMachine`` or ``BoltzmannMachine``
            instance.
        beta (float): Inverse temperature.

    Returns:
        DenseBitGibbsKernel or RBMBitGibbsKernel: The corresponding kernel.

    Raises:
        TypeError: If the model type is not supported.
    """
    quad = model.quadratic_coef.detach()
    bias = model.linear_bias.detach()
    if hasattr(model, "num_visible") and hasattr(model, "num_hidden"):
        num_visible = int(model.num_visible)
        num_hidden = int(model.num_hidden)
        if quad.shape == (num_visible, num_hidden):
            return RBMBitGibbsKernel(
                quad,
                bias[:num_visible],
                bias[num_visible : num_visible + num_hidden],
                beta=beta,
            )
    if quad.ndim == 2 and quad.shape[0] == quad.shape[1]:
        # KPP stores the quadratic coefficient in the upper triangle.
        upper = torch.triu(quad, diagonal=1)
        symmetric = upper + upper.t()
        return DenseBitGibbsKernel(symmetric, bias, beta=beta)
    raise TypeError("unsupported Boltzmann machine layout")


@dataclass
class UnbiasedEstimate:
    """Result of a batch of unbiased coupled-chain estimators.

    Attributes:
        estimates (torch.Tensor): Per-pair unbiased estimates, shape ``(B,)``.
        meeting_times (torch.Tensor): Meeting time ``tau`` of each pair.
        converged (torch.Tensor): Boolean mask of pairs that met within
            ``max_sweeps``.
        sweeps_run (int): Number of coupled sweeps executed.
        statistic_mean (torch.Tensor): Mean of the estimates over converged
            pairs.
        statistic_stderr (torch.Tensor): Standard error of the mean over
            converged pairs.
    """

    estimates: torch.Tensor
    meeting_times: torch.Tensor
    converged: torch.Tensor
    sweeps_run: int
    statistic_mean: torch.Tensor
    statistic_stderr: torch.Tensor


@torch.no_grad()
def coupled_unbiased_estimate(
    kernel,
    states_x: torch.Tensor,
    states_y: torch.Tensor,
    statistic: Callable[[torch.Tensor], torch.Tensor],
    max_sweeps: int = 10000,
    generator: Optional[torch.Generator] = None,
) -> UnbiasedEstimate:
    """Estimate ``E_pi[statistic]`` unbiasedly with coupled chains.

    Two independent chains are initialised from the *same* proposal
    distribution ``mu``: ``states_x`` and ``states_y`` must be two i.i.d.
    draws from ``mu`` (for example two independent batches from a proposal
    pool produced by SPQC/LSB), not two different marginals.  ``X_1 ~
    P(X_0, .)`` is drawn first, then for ``t >= 1`` the pair
    ``(X_{t+1}, Y_t)`` is generated jointly by the coupled kernel
    ``Pbar((X_t, Y_{t-1}), .)``.  The meeting time is ``tau = inf{t >= 1 :
    X_t = Y_{t-1}}`` and the estimator is

    .. math::

        H = f(X_0) + \\sum_{t=1}^{\\tau-1} \\big(f(X_t) - f(Y_{t-1})\\big).

    Because both chains start from the same ``mu``, the time-shifted
    correction telescopes exactly to ``E_pi[f]`` for every statistic and
    every common proposal ``mu`` (point mass, uniform, or the possibly
    biased output of an approximate sampler).  The proposal only influences
    the meeting time ``tau`` and the variance.  Note that ``H`` can have
    heavy-tailed fluctuations when ``tau`` is heavy-tailed; the reported
    ``statistic_stderr`` is the naive within-batch standard error and may
    underestimate the true error in that regime.


    Args:
        kernel: A ``DenseBitGibbsKernel`` or ``RBMBitGibbsKernel``.
        states_x (torch.Tensor): Initial states ``X_0``, shape ``(B, N)``.
        states_y (torch.Tensor): Initial states ``Y_0``, shape ``(B, N)``.
        statistic (Callable): Vectorised function mapping a ``(B, N)`` state
            batch to a ``(B,)`` tensor.
        max_sweeps (int): Maximum number of chain sweeps per pair.  Pairs
            that do not meet within ``max_sweeps`` are flagged in
            ``converged``.
        generator (torch.Generator, optional): Random number generator.

    Returns:
        UnbiasedEstimate: Per-pair estimates and diagnostic information.

    Raises:
        ValueError: If the initial state shapes are inconsistent.
    """
    if states_x.shape != states_y.shape:
        raise ValueError("states_x and states_y must have the same shape")
    x = states_x.clone().to(dtype=kernel.W.dtype, device=kernel.W.device)
    y = states_y.clone().to(dtype=kernel.W.dtype, device=kernel.W.device)
    num_pairs = x.shape[0]
    estimates = statistic(x).clone().to(torch.float64)
    meeting_times = torch.full((num_pairs,), -1, dtype=torch.long, device=x.device)
    active = torch.ones(num_pairs, dtype=torch.bool, device=x.device)

    # X_1 ~ P(X_0, .) from the initial distribution; Y_0 remains at time 0.
    x = kernel.sweep(x, generator)
    sweeps_run = 1
    t = 1
    while t <= max_sweeps and bool(active.any()):
        # Meeting test X_t == Y_{t-1}.
        met = (x == y).all(dim=-1) & active
        corr_mask = active & ~met
        if bool(corr_mask.any()):
            fx = statistic(x[corr_mask]).to(torch.float64)
            fy = statistic(y[corr_mask]).to(torch.float64)
            estimates[corr_mask] += fx - fy
        meeting_times[met] = t
        active = active & ~met
        if not bool(active.any()):
            break
        if t == max_sweeps:
            break
        # (X_{t+1}, Y_t) ~ Pbar((X_t, Y_{t-1}), .).
        x, y = kernel.coupled_sweep(x, y, generator)
        sweeps_run += 1
        t += 1

    converged = meeting_times > 0
    if bool(converged.any()):
        vals = estimates[converged]
        mean = vals.mean()
        stderr = (
            vals.std(unbiased=True) / (vals.numel() ** 0.5)
            if vals.numel() > 1
            else torch.tensor(float("nan"), dtype=torch.float64, device=x.device)
        )
    else:
        mean = torch.tensor(float("nan"), dtype=torch.float64, device=x.device)
        stderr = torch.tensor(float("nan"), dtype=torch.float64, device=x.device)
    return UnbiasedEstimate(
        estimates=estimates,
        meeting_times=meeting_times,
        converged=converged,
        sweeps_run=sweeps_run,
        statistic_mean=mean,
        statistic_stderr=stderr,
    )


@torch.no_grad()
def gibbs_sample(
    kernel,
    initial_states: torch.Tensor,
    num_sweeps: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Run ``num_sweeps`` heat-bath sweeps starting from ``initial_states``.

    Args:
        kernel: A Gibbs kernel.
        initial_states (torch.Tensor): Initial bit states, shape ``(B, N)``.
        num_sweeps (int): Number of sweeps.
        generator (torch.Generator, optional): Random number generator.

    Returns:
        torch.Tensor: States after the sweeps.
    """
    states = initial_states.clone()
    for _ in range(int(num_sweeps)):
        states = kernel.sweep(states, generator)
    return states


@torch.no_grad()
def proposal_states_from_solver(model, sampler) -> torch.Tensor:
    """Draw bit states from a black-box Ising solver.

    The solver is expected to follow the Kaiwu optimizer protocol: it
    exposes ``solve(ising_matrix)`` and returns spin samples in the
    ``(num_samples, N + 1)`` layout used by KPP, whose last column is the
    gauge spin.  ``kaiwu.cim.CIMOptimizer`` (SPQC) and
    ``kaiwu.classical.SimulatedAnnealingOptimizer`` both satisfy it.

    Args:
        model: A KPP Boltzmann machine (provides ``get_ising_matrix``).
        sampler: Optimizer used as the proposal engine.

    Returns:
        torch.Tensor: Bit states of shape ``(num_samples, num_nodes)`` on
        the model device.
    """
    samples = model.sample(sampler)
    return samples.to(dtype=model.quadratic_coef.dtype, device=model.device)


class ParallelTempering:
    """Parallel tempering (replica exchange) baseline on a beta ladder.

    Replicas at different inverse temperatures evolve with the supplied
    kernels and propose adjacent replica swaps with the Metropolis rule.

    Args:
        kernels (Sequence): Kernels with increasing ``beta`` values.  The
            last one is the target kernel.
        seed (int, optional): Seed for the internal random generator.

    Raises:
        ValueError: If fewer than two kernels are supplied.
    """

    def __init__(self, kernels: Sequence, seed: Optional[int] = None):
        if len(kernels) < 2:
            raise ValueError("ParallelTempering needs at least two replicas")
        self.kernels = list(kernels)
        self.betas = torch.tensor([float(k.beta) for k in self.kernels])
        self.num_replicas = len(self.kernels)
        self.num_nodes = self.kernels[0].num_nodes
        self.device = self.kernels[0].W.device
        self.dtype = self.kernels[0].W.dtype
        self.generator = torch.Generator(device="cpu")
        if seed is not None:
            self.generator.manual_seed(int(seed))

    @staticmethod
    def _base_energy(kernel, states: torch.Tensor) -> torch.Tensor:
        """Energy without the inverse-temperature factor."""
        return kernel.energy(states)

    @torch.no_grad()
    def run(
        self,
        initial_states: torch.Tensor,
        num_sweeps: int,
        swap_every: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the tempering dynamics.

        Args:
            initial_states (torch.Tensor): Shape ``(R, B, N)`` with one
                state batch per replica.
            num_sweeps (int): Number of replica sweeps.
            swap_every (int): Attempt replica swaps every ``swap_every``
                sweeps.

        Returns:
            tuple: ``(final_states, swap_acceptance)`` where
            ``final_states`` has shape ``(R, B, N)`` and
            ``swap_acceptance`` is a float tensor of shape ``(R - 1,)``
            with empirical acceptance rates between adjacent replicas.
        """
        states = initial_states.clone().to(dtype=self.dtype, device=self.device)
        accepts = torch.zeros(self.num_replicas - 1, dtype=torch.float64)
        attempts = 0
        for sweep in range(1, int(num_sweeps) + 1):
            for r, kernel in enumerate(self.kernels):
                states[r] = kernel.sweep(states[r], self.generator)
            if sweep % swap_every == 0:
                for r in range(self.num_replicas - 1):
                    energy_low = self._base_energy(self.kernels[r], states[r])
                    energy_high = self._base_energy(self.kernels[r + 1], states[r + 1])
                    log_alpha = (self.betas[r] - self.betas[r + 1]) * (
                        energy_high - energy_low
                    )
                    accept = torch.log(
                        torch.rand(energy_low.shape, generator=self.generator, dtype=self.dtype)
                    ) < log_alpha.to(self.dtype)
                    if bool(accept.any()):
                        lo = states[r][accept].clone()
                        states[r][accept] = states[r + 1][accept]
                        states[r + 1][accept] = lo
                        accepts[r] += float(accept.sum())
                attempts += 1
        if attempts > 0:
            accepts = accepts / (attempts * initial_states.shape[1])
        return states, accepts
