# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Quantum-assisted Ising Hopfield associative memory network."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from ..usage_stats import kpp_caller_context

__all__ = ["IsingHopfieldNetwork"]

_VALID_STORAGE_RULES = ("hebbian", "storkey", "pseudoinverse")


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_anchor_strength(anchor_strength: float) -> float:
    """Validate that ``anchor_strength`` is a finite non-negative float."""
    val = float(anchor_strength)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError("anchor_strength must be a finite non-negative number")
    return val


def _solve_ising_ground_state(sampler: Any, ising_mat: np.ndarray) -> np.ndarray:
    """Invoke a Kaiwu Ising sampler and return the lowest-energy spin vector."""
    width = ising_mat.shape[0]
    with kpp_caller_context():
        raw_solution = sampler.solve(ising_mat)
    candidates = np.atleast_2d(np.asarray(raw_solution, dtype=np.float64))
    if candidates.ndim != 2 or candidates.shape[0] == 0 or candidates.shape[1] != width:
        raise RuntimeError(
            f"Expected sampler to return spin rows of width {width}, "
            f"got shape {candidates.shape}"
        )
    # Fix the trailing gauge spin to +1 and select the minimum-energy candidate.
    aligned = candidates * candidates[:, -1:]
    energies = -np.einsum("bi,ij,bj->b", aligned, ising_mat, aligned)
    return aligned[int(np.argmin(energies)), :-1]


class IsingHopfieldNetwork(nn.Module):
    """Ising Hopfield associative memory network with Kaiwu SDK retrieval.

    Each neuron carries a bipolar spin ``s_i in {-1, +1}``. Given a symmetric,
    zero-diagonal coupling matrix ``W`` and external bias ``b``, the energy is

    ``E(s) = -0.5 * s^T W s - b^T s``

    and with an optional anchoring query ``q`` of strength ``alpha >= 0``,

    ``E_cond(s; q) = E(s) - alpha * q^T s``.

    Memory patterns can be imprinted analytically via :meth:`store_patterns`
    (``"hebbian"``, ``"storkey"``, or ``"pseudoinverse"``) or refined with
    PyTorch optimizers through the contrastive :meth:`objective`. Retrieval can
    run either via any Kaiwu SDK Ising optimizer (:meth:`retrieve`, supporting
    clamped partial-pattern completion) or via classical local relaxation
    (:meth:`relax`).

    Args:
        num_neurons: Number of bipolar spin neurons ``N >= 1``.
        coupling: Optional initial coupling matrix of shape ``(N, N)``. Only
            its strictly upper-triangular part is symmetrized so the effective
            coupling is always symmetric with zero diagonal.
        bias: Optional external field vector of shape ``(N,)``.
        dtype: Parameter floating-point dtype. Defaults to ``torch.float32``.
        device: Optional parameter device.
    """

    def __init__(
        self,
        num_neurons: int,
        coupling: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.num_neurons = _validate_positive_int(num_neurons, "num_neurons")
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        self.dtype = dtype

        if coupling is not None:
            if tuple(coupling.shape) != (self.num_neurons, self.num_neurons):
                raise ValueError(
                    f"coupling must have shape ({self.num_neurons}, {self.num_neurons}), "
                    f"got {tuple(coupling.shape)}"
                )
            w_tensor = coupling.to(device=self.device, dtype=self.dtype)
        else:
            w_tensor = torch.zeros(
                (self.num_neurons, self.num_neurons),
                device=self.device,
                dtype=self.dtype,
            )
        self.coupling = nn.Parameter(w_tensor)

        if bias is not None:
            if tuple(bias.shape) != (self.num_neurons,):
                raise ValueError(
                    f"bias must have shape ({self.num_neurons},), got {tuple(bias.shape)}"
                )
            b_tensor = bias.to(device=self.device, dtype=self.dtype)
        else:
            b_tensor = torch.zeros(
                self.num_neurons, device=self.device, dtype=self.dtype
            )
        self.bias = nn.Parameter(b_tensor)

    def _apply(self, fn, recurse: bool = True) -> IsingHopfieldNetwork:
        """Keep ``self.device`` and ``self.dtype`` synchronized on module moves."""
        module = super()._apply(fn, recurse)
        parameter = next(self.parameters(), None)
        if parameter is not None:
            self.device = parameter.device
            self.dtype = parameter.dtype
        return module

    def symmetrized_coupling(self) -> torch.Tensor:
        """Return the symmetric zero-diagonal coupling matrix ``W``."""
        upper = self.coupling.triu(1)
        return upper + upper.t()

    def store_patterns(
        self,
        patterns: torch.Tensor,
        rule: str = "hebbian",
        *,
        reset_bias: bool = True,
    ) -> None:
        """Imprint bipolar ``{-1, +1}`` memory patterns into ``self.coupling``.

        Args:
            patterns: Tensor of shape ``(P, num_neurons)`` with entries in
                ``{-1, +1}``.
            rule: Learning rule: ``"hebbian"``, ``"storkey"``, or
                ``"pseudoinverse"``.
            reset_bias: If ``True``, zero ``self.bias`` after storing patterns.

        Raises:
            ValueError: If ``rule`` is unsupported or ``patterns`` is empty,
                wrongly shaped, or not bipolar ``{-1, +1}``.
        """
        if rule not in _VALID_STORAGE_RULES:
            choices = ", ".join(_VALID_STORAGE_RULES)
            raise ValueError(f"rule must be one of ({choices}), got {rule!r}")
        if patterns.ndim != 2 or patterns.shape[0] == 0:
            raise ValueError("patterns must be a non-empty 2-D tensor (P, num_neurons)")
        if patterns.shape[1] != self.num_neurons:
            raise ValueError(
                f"patterns must have width {self.num_neurons}, "
                f"got {patterns.shape[1]}"
            )

        pat = patterns.detach().to(device=self.device, dtype=torch.float64)
        if not bool(torch.all((pat == -1.0) | (pat == 1.0))):
            raise ValueError("patterns must contain only bipolar {-1, +1} spin values")

        n_neurons = self.num_neurons
        with torch.no_grad():
            if rule == "hebbian":
                weights = (pat.t() @ pat) / float(n_neurons)
            elif rule == "storkey":
                weights = torch.zeros(
                    (n_neurons, n_neurons), device=self.device, dtype=torch.float64
                )
                for row in pat:
                    # h_{ij} = sum_{k != i, j} W_{ik} p_k (W has zero diagonal)
                    local = (weights @ row).unsqueeze(1) - weights * row.unsqueeze(0)
                    outer = torch.outer(row, row)
                    delta = (
                        outer
                        - row.unsqueeze(1) * local.t()
                        - row.unsqueeze(0) * local
                    ) / float(n_neurons)
                    weights = weights + delta
                    weights.fill_diagonal_(0.0)
                weights = 0.5 * (weights + weights.t())
            else:  # pseudoinverse
                gram = pat @ pat.t()
                weights = pat.t() @ torch.linalg.pinv(gram) @ pat
                weights = 0.5 * (weights + weights.t())

            weights.fill_diagonal_(0.0)
            self.coupling.copy_(weights.to(dtype=self.dtype))
            if reset_bias:
                self.bias.zero_()

    def energy(
        self,
        states: torch.Tensor,
        query: torch.Tensor | None = None,
        anchor_strength: float = 0.0,
    ) -> torch.Tensor:
        """Compute Hopfield energy ``E(s)`` (plus optional anchoring field).

        Args:
            states: Spin tensor of shape ``(B, num_neurons)``.
            query: Optional anchoring query of shape ``(num_neurons,)`` or
                ``(B, num_neurons)``.
            anchor_strength: Non-negative weight ``alpha`` on ``-alpha * q^T s``.

        Returns:
            torch.Tensor: Energies of shape ``(B,)``.
        """
        alpha = _validate_anchor_strength(anchor_strength)
        if alpha > 0.0 and query is None:
            raise ValueError("query is required when anchor_strength > 0")
        s = states.to(device=self.device, dtype=self.dtype)
        w = self.symmetrized_coupling()
        total = -0.5 * torch.sum((s @ w) * s, dim=-1) - s @ self.bias
        if alpha > 0.0 and query is not None:
            q = query.to(device=self.device, dtype=self.dtype)
            if q.ndim == 1:
                total = total - alpha * (s @ q)
            else:
                total = total - alpha * torch.sum(s * q, dim=-1)
        return total

    def forward(
        self,
        states: torch.Tensor,
        query: torch.Tensor | None = None,
        anchor_strength: float = 0.0,
    ) -> torch.Tensor:
        """Compute the Hopfield energy. Same as :meth:`energy`."""
        return self.energy(states, query=query, anchor_strength=anchor_strength)

    def _validate_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Validate and normalize a 1-D boolean clamping mask."""
        bool_mask = mask.to(device=self.device, dtype=torch.bool)
        if bool_mask.ndim != 1 or bool_mask.shape[0] != self.num_neurons:
            raise ValueError(
                f"mask must be a 1-D boolean tensor of length {self.num_neurons}, "
                f"got {tuple(mask.shape)}"
            )
        return bool_mask

    def ising_matrix(
        self,
        query: torch.Tensor | None = None,
        anchor_strength: float = 0.0,
        mask: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Build the symmetric zero-diagonal Kaiwu Ising matrix for retrieval.

        For free spins ``s_F`` and ``z = [s_F, 1]``, ``-z^T J z`` equals the
        Hopfield energy ``E_cond(s; q)`` up to a state-independent constant.
        When ``mask`` marks known neurons (``True``), clamped spins are folded
        into the local field of the remaining free neurons, reducing the
        submitted Ising problem size to ``(num_free + 1, num_free + 1)``.

        Args:
            query: Optional 1-D query vector of shape ``(num_neurons,)``.
                Required when ``anchor_strength > 0`` or when ``mask`` clamps
                at least one neuron.
            anchor_strength: Non-negative anchoring weight ``alpha``.
            mask: Optional 1-D boolean tensor where ``True`` marks clamped
                neurons fixed to ``query[mask]``.

        Returns:
            numpy.ndarray: Symmetric zero-diagonal Ising matrix.
        """
        alpha = _validate_anchor_strength(anchor_strength)
        if alpha > 0.0 and query is None:
            raise ValueError("query is required when anchor_strength > 0")

        with torch.no_grad():
            w = self.symmetrized_coupling()
            field = self.bias.clone()
            q_vec: torch.Tensor | None = None
            if query is not None:
                q_vec = query.detach().to(device=self.device, dtype=self.dtype).reshape(-1)
                if q_vec.shape[0] != self.num_neurons:
                    raise ValueError(
                        f"query must have length {self.num_neurons}, "
                        f"got {q_vec.shape[0]}"
                    )
                if alpha > 0.0:
                    field = field + alpha * q_vec

            if mask is None:
                free_w = w
                free_field = field
            else:
                clamped_mask = self._validate_mask(mask)
                free_mask = ~clamped_mask
                if bool(clamped_mask.any()) and q_vec is None:
                    raise ValueError("query is required when mask clamps any neuron")
                free_w = w[free_mask][:, free_mask]
                free_field = field[free_mask]
                if bool(clamped_mask.any()) and q_vec is not None:
                    free_field = free_field + w[free_mask][:, clamped_mask] @ q_vec[clamped_mask]

            n_free = free_field.shape[0]
            ising_mat = torch.zeros(
                (n_free + 1, n_free + 1), device=self.device, dtype=self.dtype
            )
            if n_free > 0:
                ising_mat[:-1, :-1] = 0.5 * free_w
                half_field = 0.5 * free_field
                ising_mat[:-1, -1] = half_field
                ising_mat[-1, :-1] = half_field
            return ising_mat.cpu().numpy()

    def retrieve(
        self,
        queries: torch.Tensor,
        sampler: Any,
        *,
        anchor_strength: float = 0.0,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Retrieve lowest-energy memory states using a Kaiwu Ising optimizer.

        Args:
            queries: Batch of query vectors of shape ``(B, num_neurons)``.
            sampler: Kaiwu SDK optimizer implementing ``solve(ising_mat)``.
            anchor_strength: Non-negative anchoring weight on each query.
            mask: Optional 1-D boolean clamping mask shared across the batch.

        Returns:
            torch.Tensor: Retrieved bipolar states of shape ``(B, num_neurons)``.

        Raises:
            ValueError: If ``queries`` has invalid shape or ``anchor_strength``
                is negative.
            RuntimeError: If ``sampler.solve`` returns an empty or malformed
                spin pool.
        """
        _validate_anchor_strength(anchor_strength)
        if queries.ndim != 2 or queries.shape[1] != self.num_neurons:
            raise ValueError(
                f"queries must have shape (B, {self.num_neurons}), "
                f"got {tuple(queries.shape)}"
            )
        q_batch = queries.detach().to(device=self.device, dtype=self.dtype)
        clamped_mask = self._validate_mask(mask) if mask is not None else None
        if clamped_mask is not None and bool(clamped_mask.all()):
            return q_batch.clone()

        free_mask = None if clamped_mask is None else ~clamped_mask
        results: list[torch.Tensor] = []
        for idx in range(q_batch.shape[0]):
            q_row = q_batch[idx]
            ising_mat = self.ising_matrix(
                query=q_row, anchor_strength=anchor_strength, mask=clamped_mask
            )
            best_np = _solve_ising_ground_state(sampler, ising_mat)
            best_free = torch.as_tensor(
                best_np, device=self.device, dtype=self.dtype
            )
            if free_mask is None:
                results.append(best_free)
            else:
                full = q_row.clone()
                full[free_mask] = best_free
                results.append(full)

        return torch.stack(results, dim=0)

    def relax(
        self,
        queries: torch.Tensor,
        num_steps: int = 20,
        *,
        mode: str = "async",
        anchor_strength: float = 0.0,
        mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Run classical asynchronous or synchronous Hopfield relaxation.

        Args:
            queries: Initial spin states of shape ``(B, num_neurons)``.
            num_steps: Number of full sweeps (``"async"``) or parallel updates
                (``"sync"``).
            mode: ``"async"`` (random-order single-spin updates guaranteeing
                monotone energy descent) or ``"sync"`` (parallel sign updates).
            anchor_strength: Non-negative anchoring weight on initial queries.
            mask: Optional 1-D boolean clamping mask (``True`` stays fixed).
            generator: Optional CPU :class:`torch.Generator` for reproducible
                asynchronous update orders.

        Returns:
            torch.Tensor: Relaxed spin states of shape ``(B, num_neurons)``.
        """
        num_steps = _validate_positive_int(num_steps, "num_steps")
        alpha = _validate_anchor_strength(anchor_strength)
        if mode not in ("async", "sync"):
            raise ValueError(f"mode must be 'async' or 'sync', got {mode!r}")
        if queries.ndim != 2 or queries.shape[1] != self.num_neurons:
            raise ValueError(
                f"queries must have shape (B, {self.num_neurons}), "
                f"got {tuple(queries.shape)}"
            )

        with torch.no_grad():
            q_batch = queries.detach().to(device=self.device, dtype=self.dtype)
            states = q_batch.clone()
            w = self.symmetrized_coupling()
            clamped_mask = self._validate_mask(mask) if mask is not None else None
            if clamped_mask is not None and bool(clamped_mask.all()):
                return states
            free_indices = (
                list(range(self.num_neurons))
                if clamped_mask is None
                else torch.nonzero(~clamped_mask, as_tuple=False).reshape(-1).tolist()
            )
            anchor_field = (
                alpha * q_batch
                if alpha > 0.0
                else torch.zeros_like(q_batch)
            )

            for _ in range(num_steps):
                if mode == "sync":
                    fields = states @ w + self.bias + anchor_field
                    updated = torch.where(
                        fields > 0,
                        torch.ones_like(states),
                        torch.where(fields < 0, -torch.ones_like(states), states),
                    )
                    if clamped_mask is None:
                        states = updated
                    else:
                        states = torch.where(clamped_mask.unsqueeze(0), states, updated)
                else:
                    order = torch.randperm(
                        len(free_indices), generator=generator
                    ).tolist()
                    for pos in order:
                        neuron = free_indices[pos]
                        field = (
                            states @ w[:, neuron]
                            + self.bias[neuron]
                            + anchor_field[:, neuron]
                        )
                        cur = states[:, neuron]
                        states[:, neuron] = torch.where(
                            field > 0,
                            torch.ones_like(cur),
                            torch.where(field < 0, -torch.ones_like(cur), cur),
                        )
            return states

    def objective(
        self,
        positive_states: torch.Tensor,
        negative_states: torch.Tensor,
    ) -> torch.Tensor:
        """Compute contrastive energy difference for gradient-based training.

        Args:
            positive_states: Target memory states of shape ``(B_pos, num_neurons)``.
            negative_states: Model/retrieved states of shape ``(B_neg, num_neurons)``.

        Returns:
            torch.Tensor: Scalar ``mean(E(positive)) - mean(E(negative))``.
        """
        pos = positive_states.detach().to(device=self.device, dtype=self.dtype)
        neg = negative_states.detach().to(device=self.device, dtype=self.dtype)
        return self.energy(pos).mean() - self.energy(neg).mean()

    @staticmethod
    def pattern_overlap(
        states: torch.Tensor,
        patterns: torch.Tensor,
    ) -> torch.Tensor:
        """Compute magnetization overlap ``(states @ patterns.T) / N``.

        Args:
            states: Bipolar states of shape ``(B, N)``.
            patterns: Reference patterns of shape ``(P, N)``.

        Returns:
            torch.Tensor: Overlap matrix of shape ``(B, P)`` in ``[-1, 1]``.
        """
        if states.ndim != 2 or patterns.ndim != 2 or states.shape[1] != patterns.shape[1]:
            raise ValueError(
                "states and patterns must be 2-D tensors with matching neuron width"
            )
        p = patterns.to(device=states.device, dtype=states.dtype)
        return (states @ p.t()) / float(states.shape[1])
