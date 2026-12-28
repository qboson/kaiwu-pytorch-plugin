# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Sparse mixture of experts with joint Ising routing over chunks of tokens."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
import torch
from torch import nn

from .._kaiwu_compat import qubo_matrix_to_ising_matrix
from ..usage_stats import kpp_caller_context

__all__ = ["QMoEConfig", "IsingMoERouter", "QMoELayer"]


@dataclass
class QMoEConfig:
    """Configuration for sparse expert routing.

    Attributes:
        num_experts: Number of available experts.
        top_k: Target number of experts per token.
        capacity_penalty: Weight of the squared per-token cardinality error.
        balance_penalty: Weight of the squared per-expert load error in each chunk.
        coupling_strength: Scale of the pairwise co-routing energy.
        learnable_coupling: Train the expert interactions. If false, store a fixed buffer.
        max_tokens_per_qubo: Maximum token count in one joint solve.
        temperature: Positive softmax temperature for the gate.
        enforce_exact_topk: Repair sampler cardinality errors by minimum-energy flips.
        use_ising: Solve the joint QUBO. If false, use independent greedy top-k.
    """

    num_experts: int = 4
    top_k: int = 2
    capacity_penalty: float = 4.0
    balance_penalty: float = 1.0
    coupling_strength: float = 0.5
    learnable_coupling: bool = True
    max_tokens_per_qubo: int = 8
    temperature: float = 1.0
    enforce_exact_topk: bool = True
    use_ising: bool = True

    def __post_init__(self) -> None:
        for name in ("num_experts", "top_k", "max_tokens_per_qubo"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_experts < 2 or self.top_k > self.num_experts:
            raise ValueError("num_experts must be >= 2 and top_k must be <= num_experts")
        for name in ("capacity_penalty", "balance_penalty", "coupling_strength", "temperature"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a finite non-negative number")
        if self.temperature == 0:
            raise ValueError("temperature must be positive")
        for name in ("learnable_coupling", "enforce_exact_topk", "use_ising"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")


def _repair_cardinality(qubo: np.ndarray, mask: np.ndarray, top_k: int) -> None:
    """Repairs violating rows in place using the full chunk's energy change per flip."""
    binary = mask.reshape(-1)
    for token in np.flatnonzero(mask.sum(axis=1) != top_k):
        row = mask[token]
        difference = top_k - int(row.sum())
        step = 1 if difference > 0 else -1
        for _ in range(abs(difference)):
            candidates = token * row.size + np.flatnonzero(row == (step < 0))
            # E(z + step*u_i) - E(z) = 2*step*(Qz)_i + Q_ii for symmetric Q.
            costs = 2 * step * (qubo[candidates] @ binary) + qubo[candidates, candidates]
            binary[candidates[costs.argmin()]] += step


class IsingMoERouter(nn.Module):
    """Routes tokens using affinity, cardinality, batch load and expert interactions.

    Args:
        d_model: Input feature dimension.
        sampler: Kaiwu optimizer whose solve method returns one or more spin rows
            maximizing the Ising quadratic form. Optional for greedy routing.
        config: Routing configuration. Defaults to QMoEConfig().
    """

    def __init__(self, d_model: int, sampler: Any = None, config: QMoEConfig | None = None):
        super().__init__()
        self.config = config or QMoEConfig()
        self.sampler = sampler
        experts = self.config.num_experts
        self.gate = nn.Linear(d_model, experts)
        coupling = torch.zeros(experts, experts)
        if self.config.learnable_coupling:
            self.coupling_raw = nn.Parameter(coupling)
        else:
            self.register_buffer("coupling_raw", coupling)
        self._last_stats = {}

    def get_coupling_matrix(self) -> torch.Tensor:
        """Returns the symmetric expert interactions with self-interactions removed."""
        coupling = 0.5 * (self.coupling_raw + self.coupling_raw.T)
        return coupling - coupling.diagonal().diag()

    def build_qubo_matrix(self, scores: torch.Tensor) -> np.ndarray:
        """Builds the symmetric Q for a single (tokens, experts) affinity matrix.

        Variables are flattened token first. Expanding the two squared penalties
        omits the constant capacity_penalty*T*k**2 + balance_penalty*E*(T*k/E)**2.
        """
        cfg = self.config
        if scores.ndim != 2 or scores.shape[1] != cfg.num_experts:
            raise ValueError("scores must have shape (tokens, num_experts)")
        tokens, experts = scores.shape
        target = tokens * cfg.top_k / experts
        coupling = self.get_coupling_matrix().detach().double().cpu().numpy()
        within_token = cfg.capacity_penalty + 0.5 * cfg.coupling_strength * coupling
        qubo = np.kron(np.eye(tokens), within_token)
        qubo += np.kron(np.ones((tokens, tokens)), cfg.balance_penalty * np.eye(experts))
        linear = scores.detach().double().cpu().numpy().ravel().copy()
        linear += 2 * (cfg.capacity_penalty * cfg.top_k + cfg.balance_penalty * target)
        qubo[np.diag_indices_from(qubo)] -= linear
        return qubo

    @staticmethod
    def evaluate_qubo_energy(qubo: np.ndarray, binary: np.ndarray) -> float:
        """Returns z^T Q z for a flattened or token-by-expert routing mask."""
        binary = np.asarray(binary).reshape(-1)
        return float(binary @ qubo @ binary)

    def _solve_chunk(self, scores: torch.Tensor) -> tuple[torch.Tensor, int, float]:
        """Selects the lowest-QUBO-energy sample and optionally repairs it."""
        qubo = self.build_qubo_matrix(scores)
        ising_mat, _ = qubo_matrix_to_ising_matrix(qubo)
        ising_mat = ising_mat / max(float(np.abs(ising_mat).max()), 1e-12)
        with kpp_caller_context("qmoe"):
            start = time.perf_counter()
            solution = self.sampler.solve(ising_mat)
            elapsed = time.perf_counter() - start
        spins = np.atleast_2d(np.asarray(solution, dtype=np.float64))
        width = scores.numel() + 1
        if spins.ndim != 2 or spins.shape[0] == 0 or spins.shape[1] != width:
            raise RuntimeError(
                f"sampler must return spin rows of length {width}, got {spins.shape}"
            )
        if not np.all((spins == 1) | (spins == -1)):
            raise RuntimeError("sampler spins must be -1 or +1")
        samples = (spins[:, :-1] * spins[:, -1:] + 1) / 2
        energies = ((samples @ qubo) * samples).sum(axis=1)
        mask = samples[energies.argmin()].reshape(scores.shape)
        violations = int(np.count_nonzero(mask.sum(axis=1) != self.config.top_k))
        if violations and self.config.enforce_exact_topk:
            _repair_cardinality(qubo, mask, self.config.top_k)
        return torch.as_tensor(mask, device=scores.device, dtype=scores.dtype), violations, elapsed

    @torch.no_grad()
    def _routing_mask(self, scores: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Selects experts and records statistics for the flattened batch."""
        cfg = self.config
        chunks = violations = 0
        solver_time = 0.0
        mask = torch.zeros_like(scores)
        if cfg.use_ising:
            if self.sampler is None:
                raise ValueError("IsingMoERouter requires a sampler when use_ising=True")
            for start in range(0, len(scores), cfg.max_tokens_per_qubo):
                block = slice(start, start + cfg.max_tokens_per_qubo)
                mask[block], errors, elapsed = self._solve_chunk(scores[block])
                chunks += 1
                violations += errors
                solver_time += elapsed
        else:
            mask.scatter_(1, logits.topk(cfg.top_k, dim=1).indices, 1)

        # Evaluate the same constant-free energy for both routes without building
        # a dense QUBO for the greedy baseline.
        counts = mask.sum(dim=1)
        energy = -(scores * mask).sum()
        energy += cfg.capacity_penalty * (counts * (counts - 2 * cfg.top_k)).sum()
        energy += 0.5 * cfg.coupling_strength * ((mask @ self.get_coupling_matrix()) * mask).sum()
        for block in mask.split(cfg.max_tokens_per_qubo):
            loads = block.sum(dim=0)
            target = len(block) * cfg.top_k / cfg.num_experts
            energy += cfg.balance_penalty * (loads * (loads - 2 * target)).sum()
        loads = np.asarray(mask.sum(dim=0, dtype=torch.int64).tolist())
        shares = loads[loads > 0] / max(loads.sum(), 1)
        self._last_stats = {
            "qubo_energy": energy.item(),
            "expert_loads": loads.tolist(),
            "load_cv": float(loads.std() / loads.mean()) if shares.size else 0.0,
            "load_entropy": float(-np.dot(shares, np.log(shares))),
            "active_experts": int(shares.size),
            "raw_cardinality_violations": violations,
            "qubo_chunks": chunks,
            "solver_time_s": solver_time,
        }
        return mask

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns normalized dispatch weights and a binary mask for each input token.

        Args:
            x: Tensor of shape (batch, d_model) or (batch, sequence, d_model).

        Returns:
            Two tensors with the input's leading dimensions and num_experts columns.
            A token with no selected expert receives zero weights when repair is disabled.
        """
        if x.ndim not in (2, 3):
            raise ValueError("x must have shape (batch, d_model) or (batch, sequence, d_model)")
        cfg = self.config
        logits = self.gate(x.reshape(-1, x.shape[-1])) / cfg.temperature
        probs = logits.softmax(dim=-1)
        mask = self._routing_mask(probs, logits)
        selected = logits.masked_fill(mask == 0, -torch.inf)
        selected = torch.where(mask.any(dim=-1, keepdim=True), selected, 0.0)
        weights = selected.softmax(dim=-1) * mask
        if torch.is_grad_enabled():
            # Straight-through relaxation: the derivative of (p^T J p)/2 is Jp.
            # Estimate the interaction cost against soft inclusion counts k*probs.
            soft = probs
            if cfg.use_ising and cfg.coupling_strength:
                marginal = (cfg.top_k * probs) @ self.get_coupling_matrix()
                soft = (logits - cfg.coupling_strength * marginal / cfg.temperature).softmax(-1)
            weights = weights.detach() + (soft - soft.detach())
        shape = (*x.shape[:-1], cfg.num_experts)
        return weights.reshape(shape), mask.reshape(shape)

    def get_last_stats(self) -> dict:
        """Returns final loads, population CV, entropy (nats), and solver telemetry.

        qubo_energy sums the dispatched masks' constant-free energies over chunks.
        raw_cardinality_violations counts tokens before repair. qubo_chunks and
        solver_time_s count only calls to the sampler.
        """
        return deepcopy(self._last_stats)

    def coupling_regularization_loss(self) -> torch.Tensor:
        """Returns the mean squared effective expert interaction."""
        return self.get_coupling_matrix().square().mean()

    def soft_load_balance_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the squared deviation of mean gate probabilities from uniform."""
        probs = (self.gate(x) / self.config.temperature).reshape(-1, self.config.num_experts)
        mean_load = probs.softmax(-1).sum(0) / max(len(probs), 1)
        return self.config.num_experts * (mean_load - mean_load.mean()).square().sum()


class QMoELayer(nn.Module):
    """Evaluates each expert on its assigned tokens and combines their outputs.

    Args:
        d_model: Feature dimension of the input and each expert's output.
        sampler: Optimizer passed to IsingMoERouter.
        config: Routing configuration.
        hidden_dim: Width of each default GELU MLP. Defaults to four times d_model.
        experts: Optional sequence of num_experts token-wise PyTorch modules.
    """

    def __init__(
        self, d_model: int, sampler: Any = None, config: QMoEConfig | None = None,
        *, hidden_dim: int | None = None, experts: Sequence[nn.Module] | None = None,
    ):
        super().__init__()
        self.router = IsingMoERouter(d_model, sampler, config)
        count = self.router.config.num_experts
        if experts is None:
            width = 4 * d_model if hidden_dim is None else hidden_dim
            if width < 1:
                raise ValueError("hidden_dim must be positive")
            experts = [
                nn.Sequential(nn.Linear(d_model, width), nn.GELU(), nn.Linear(width, d_model))
                for _ in range(count)
            ]
        if len(experts) != count or not all(isinstance(expert, nn.Module) for expert in experts):
            raise ValueError("experts must contain num_experts PyTorch modules")
        self.experts = nn.ModuleList(experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the weighted sum of active experts with the same shape as x."""
        weights, mask = self.router(x)
        if not mask.any():
            # No expert runs, but a training loss still needs a zero gradient path.
            return x * (weights.sum() * 0)
        tokens = x.reshape(-1, x.shape[-1])
        mask = mask.reshape(-1, len(self.experts))
        weights = weights.reshape_as(mask)
        output = torch.zeros_like(tokens)
        for index, expert in enumerate(self.experts):
            rows = mask[:, index].nonzero(as_tuple=True)[0]
            if rows.numel():
                values = expert(tokens.index_select(0, rows))
                output.index_add_(0, rows, values * weights[rows, index, None])
        return output.reshape_as(x)

    def get_last_stats(self) -> dict:
        """Returns routing statistics from the last forward pass."""
        return self.router.get_last_stats()

    def coupling_regularization_loss(self) -> torch.Tensor:
        """Returns the router's interaction penalty for an auxiliary training loss."""
        return self.router.coupling_regularization_loss()

    def soft_load_balance_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the soft load penalty for x without invoking the sampler."""
        return self.router.soft_load_balance_loss(x)
