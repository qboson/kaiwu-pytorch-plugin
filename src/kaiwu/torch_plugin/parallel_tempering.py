# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Parallel Tempering (Replica Exchange MCMC) Ising sampler.

Provides a drop-in local sampler implementing the ``solve(ising_mat)`` contract
expected by ``AbstractBoltzmannMachine.sample(sampler)`` (including
``RestrictedBoltzmannMachine``, ``BoltzmannMachine``, and
``GaussianBernoulliRestrictedBoltzmannMachine``).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class ParallelTemperingSampler:
    """Replica-exchange MCMC sampler for Kaiwu Ising matrices.

    Runs multiple replicas in parallel across an inverse-temperature ladder
    ``0 < beta_0 < ... < beta_{R-1} = target_beta`` (default ``target_beta=1.0``
    for exact Boltzmann sampling of Kaiwu-PyTorch-Plugin models) with
    heat-bath single-spin sweeps and alternating even-odd Metropolis replica
    exchanges.

    The Kaiwu Ising Hamiltonian convention is ``H(s) = -s^T J s`` for
    ``s in {-1, +1}^M`` with symmetric zero-diagonal matrix ``J``.

    Args:
        num_samples: Number of spin configurations returned by ``solve()``.
        num_replicas: Number of temperature replicas (must be >= 2 for swaps,
            or 1 for single-temperature Gibbs sampling).
        beta_min: Lowest inverse temperature (hottest replica, > 0).
        target_beta: Highest inverse temperature (target replica, default 1.0).
        burn_in: Number of sweep-and-swap iterations discarded before sampling.
        sweeps_per_sample: Number of sweep-and-swap iterations between samples.
        betas: Optional explicit increasing sequence of inverse temperatures
            ending at the target replica temperature.
        seed: Optional random seed for reproducible sampling.
    """

    def __init__(
        self,
        num_samples: int = 64,
        num_replicas: int = 8,
        beta_min: float = 0.1,
        target_beta: float = 1.0,
        burn_in: int = 50,
        sweeps_per_sample: int = 2,
        betas: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be a positive integer.")
        if burn_in < 0:
            raise ValueError("burn_in must be non-negative.")
        if sweeps_per_sample <= 0:
            raise ValueError("sweeps_per_sample must be a positive integer.")

        if betas is not None:
            beta_arr = np.asarray(betas, dtype=np.float64).ravel()
            if beta_arr.size == 0:
                raise ValueError("betas must not be empty.")
            if np.any(beta_arr <= 0.0):
                raise ValueError("All beta values must be strictly positive.")
            if np.any(np.diff(beta_arr) <= 0.0):
                raise ValueError("betas must be strictly increasing.")
            self.betas = beta_arr
        else:
            if num_replicas <= 0:
                raise ValueError("num_replicas must be a positive integer.")
            if beta_min <= 0.0 or target_beta <= 0.0:
                raise ValueError("beta_min and target_beta must be positive.")
            if num_replicas == 1:
                self.betas = np.array([float(target_beta)], dtype=np.float64)
            else:
                if beta_min >= target_beta:
                    raise ValueError(
                        "beta_min must be strictly less than target_beta "
                        "when num_replicas > 1."
                    )
                self.betas = np.geomspace(
                    float(beta_min),
                    float(target_beta),
                    num=num_replicas,
                    dtype=np.float64,
                )

        self.num_samples = int(num_samples)
        self.burn_in = int(burn_in)
        self.sweeps_per_sample = int(sweeps_per_sample)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.last_swap_acceptance_rate: float = 0.0

    @staticmethod
    def ising_energy(spins: np.ndarray, ising_mat: np.ndarray) -> np.ndarray:
        """Compute Kaiwu Ising energy ``H(s) = -s^T J s`` for a batch of spins.

        Args:
            spins: Spin array of shape ``(batch, num_vars)`` with values in ``{-1, +1}``.
            ising_mat: Symmetric zero-diagonal Ising matrix of shape ``(num_vars, num_vars)``.

        Returns:
            Energy array of shape ``(batch,)``.
        """
        return -np.einsum("bi,ij,bj->b", spins, ising_mat, spins)

    def _heat_bath_sweep(
        self,
        spins: np.ndarray,
        ising_mat: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        """Perform one vectorized heat-bath Gibbs sweep across all replicas."""
        num_replicas, num_vars = spins.shape
        betas = self.betas
        order = rng.permutation(num_vars)

        for idx in order:
            # Local coupling sum_j J_{i,j} s_j for all replicas
            local_field = spins @ ising_mat[:, idx]
            # Delta H = H(s_i=-1) - H(s_i=+1) = 4 * sum_j J_{i,j} s_j
            logits = np.clip(4.0 * betas * local_field, -50.0, 50.0)
            prob_plus = 1.0 / (1.0 + np.exp(-logits))
            draws = rng.random(num_replicas)
            spins[:, idx] = np.where(draws < prob_plus, 1.0, -1.0)

    def _replica_exchange(
        self,
        spins: np.ndarray,
        ising_mat: np.ndarray,
        parity: int,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        """Attempt Metropolis swaps between adjacent replicas of given parity."""
        num_replicas = spins.shape[0]
        if num_replicas < 2:
            return 0, 0

        energies = self.ising_energy(spins, ising_mat)
        accepted = 0
        attempted = 0

        for idx in range(parity, num_replicas - 1, 2):
            attempted += 1
            delta_beta = self.betas[idx + 1] - self.betas[idx]
            delta_e = energies[idx + 1] - energies[idx]
            log_alpha = delta_beta * delta_e

            if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
                tmp = spins[idx].copy()
                spins[idx] = spins[idx + 1]
                spins[idx + 1] = tmp
                energies[idx], energies[idx + 1] = energies[idx + 1], energies[idx]
                accepted += 1

        return accepted, attempted

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Sample spin configurations from the Ising matrix at ``target_beta``.

        Args:
            ising_mat: Square Ising coupling matrix of shape ``(M, M)``.

        Returns:
            Spin array of shape ``(num_samples, M)`` with values in ``{-1.0, +1.0}``
            and dtype ``float32``.

        Raises:
            ValueError: If ``ising_mat`` is not a non-empty square 2-D matrix.
        """
        mat = np.asarray(ising_mat, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
            raise ValueError(
                f"ising_mat must be a non-empty square 2-D array, got shape {mat.shape}."
            )

        # Symmetrize and zero diagonal to match H(s) = -s^T J s cleanly
        sym_mat = 0.5 * (mat + mat.T)
        np.fill_diagonal(sym_mat, 0.0)

        num_replicas = len(self.betas)
        num_vars = sym_mat.shape[0]
        rng = self._rng

        spins = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float64),
            size=(num_replicas, num_vars),
        )

        total_accepted = 0
        total_attempted = 0
        step_idx = 0

        for _ in range(self.burn_in):
            self._heat_bath_sweep(spins, sym_mat, rng)
            acc, att = self._replica_exchange(spins, sym_mat, step_idx % 2, rng)
            total_accepted += acc
            total_attempted += att
            step_idx += 1

        samples = np.empty((self.num_samples, num_vars), dtype=np.float32)
        for sample_idx in range(self.num_samples):
            for _ in range(self.sweeps_per_sample):
                self._heat_bath_sweep(spins, sym_mat, rng)
                acc, att = self._replica_exchange(spins, sym_mat, step_idx % 2, rng)
                total_accepted += acc
                total_attempted += att
                step_idx += 1
            samples[sample_idx] = spins[-1].astype(np.float32)

        self.last_swap_acceptance_rate = (
            float(total_accepted / total_attempted) if total_attempted > 0 else 0.0
        )
        return samples