# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Ising sampler backends for Bilateral QBM-VAE training and evaluation.

Supports:
- ``local_sa``: Offline NumPy Boltzmann Metropolis-Hastings / simulated
  annealing sampler requiring no Kaiwu license (ideal for CI and offline runs).
- ``sa``: Kaiwu SDK ``SimulatedAnnealingOptimizer``.
- ``cim``: Kaiwu SDK ``CIMOptimizer`` wrapped with ``PrecisionReducer``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class LocalBoltzmannSampler:
    """Vectorized Metropolis-Hastings / annealing sampler for Kaiwu Ising matrices.

    Follows the Kaiwu SDK energy convention ``H(s) = -s^T J s`` where the final
    coordinate is the auxiliary gauge spin (fixed to ``+1`` during thermal
    updates). Returns spin arrays of shape ``(num_reads, n_spins)`` with values
    in ``{-1.0, +1.0}``.

    Args:
        num_reads: Number of parallel Markov chains returned per ``solve`` call.
        num_sweeps: Number of full-spin sweeps per call.
        beta_start: Initial inverse temperature.
        beta_end: Final inverse temperature (``1.0`` targets the Boltzmann
            distribution ``exp(-H(s))``).
        seed: Random seed for reproducible sampling.
    """

    def __init__(
        self,
        num_reads: int = 32,
        num_sweeps: int = 10,
        beta_start: float = 0.5,
        beta_end: float = 1.0,
        seed: int = 42,
    ) -> None:
        if num_reads < 1:
            raise ValueError("num_reads must be at least 1")
        if num_sweeps < 1:
            raise ValueError("num_sweeps must be at least 1")
        self.num_reads = int(num_reads)
        self.num_sweeps = int(num_sweeps)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.rng = np.random.default_rng(seed)

    def solve(self, ising_matrix: np.ndarray) -> np.ndarray:
        """Draw spin configurations from the Ising matrix ``ising_matrix``."""
        j_mat = np.asarray(ising_matrix, dtype=np.float64)
        if j_mat.ndim != 2 or j_mat.shape[0] != j_mat.shape[1] or j_mat.shape[0] < 2:
            raise ValueError(
                f"ising_matrix must be square with size >= 2, got {j_mat.shape}"
            )
        j_mat = 0.5 * (j_mat + j_mat.T)
        np.fill_diagonal(j_mat, 0.0)
        num_vars = j_mat.shape[0]

        spins = self.rng.choice(
            np.array([-1.0, 1.0], dtype=np.float64),
            size=(self.num_reads, num_vars),
        )
        # Fix the auxiliary reference spin to +1 for gauge-consistent sampling.
        spins[:, -1] = 1.0
        fields = spins @ j_mat
        betas = np.linspace(self.beta_start, self.beta_end, self.num_sweeps)

        for beta in betas:
            for idx in range(num_vars - 1):
                # H = -s^T J s => flipping spin idx changes H by +4 * s_i * (J s)_i.
                delta_h = 4.0 * spins[:, idx] * fields[:, idx]
                accept = (delta_h <= 0.0) | (
                    self.rng.random(self.num_reads)
                    < np.exp(-beta * np.clip(delta_h, 0.0, 50.0))
                )
                if np.any(accept):
                    old_spin = spins[accept, idx].copy()
                    spins[accept, idx] = -old_spin
                    fields[accept] -= (2.0 * old_spin)[:, None] * j_mat[idx]

        return spins


def create_sampler(
    backend: str = "local_sa",
    *,
    num_reads: int = 32,
    num_sweeps: int = 10,
    seed: int = 42,
    task_name: str = "bivae_cpi_qbm",
    save_dir: str | Path = "checkpoints",
    precision: int = 8,
) -> Any:
    """Instantiate an Ising sampler compatible with ``BoltzmannMachine.sample``.

    Args:
        backend: One of ``"local_sa"``, ``"sa"``, or ``"cim"``.
        num_reads: Number of candidate spin states per solve call.
        num_sweeps: Number of annealing sweeps (``local_sa``) or iterations per
            temperature (``sa``).
        seed: Random seed for classical/local samplers.
        task_name: Cloud task name used when ``backend == "cim"``.
        save_dir: Checkpoint directory set on ``kw.common.CheckpointManager``
            before constructing ``CIMOptimizer``.
        precision: Bit precision for ``PrecisionReducer`` when ``backend == "cim"``.

    Returns:
        Sampler object exposing ``solve(ising_matrix)``.

    Raises:
        ValueError: If ``backend`` is not supported.
    """
    if backend == "local_sa":
        return LocalBoltzmannSampler(
            num_reads=num_reads,
            num_sweeps=num_sweeps,
            seed=seed,
        )

    import kaiwu as kw  # pylint: disable=import-outside-toplevel

    if backend == "sa":
        return kw.classical.SimulatedAnnealingOptimizer(
            initial_temperature=10.0,
            alpha=0.95,
            cutoff_temperature=0.01,
            iterations_per_t=max(10, int(num_sweeps)),
            size_limit=max(1, int(num_reads)),
            rand_seed=int(seed),
            process_num=1,
        )

    if backend == "cim":
        from kaiwu.torch_plugin._kaiwu_compat import (  # pylint: disable=import-outside-toplevel
            PrecisionReducer,
            normalize_task_mode,
        )

        checkpoint_dir = Path(save_dir).resolve()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        kw.common.CheckpointManager.save_dir = str(checkpoint_dir)
        cim_kwargs: dict[str, Any] = {
            "task_name": task_name,
            "wait": True,
            "sample_number": max(1, int(num_reads)),
        }
        task_mode = normalize_task_mode("sampling")
        if task_mode is not None:
            cim_kwargs["task_mode"] = task_mode
        optimizer = kw.cim.CIMOptimizer(**cim_kwargs)
        return PrecisionReducer(optimizer, precision=int(precision))

    raise ValueError(
        f"Unsupported sampler backend {backend!r}. Expected 'local_sa', 'sa', or 'cim'."
    )
