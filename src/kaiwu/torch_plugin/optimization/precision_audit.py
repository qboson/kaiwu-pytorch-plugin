"""Precision auditing and deterministic offline sampling for CIM QUBO workloads.

This module provides three building blocks for deploying QUBO / Ising workloads on
Coherent Ising Machines (CIM) with finite-precision coupling registers:

1. Exact QUBO <-> Ising conversion with an energy-conservation invariant.
2. Penalty-floor dynamic-range compression before fixed-point CIM quantization,
   preventing sparse large constraint penalties from crushing small objective
   coefficients into quantization noise.
3. A deterministic parallel-tempering (replica-exchange) Ising sampler for local
   CI verification when cloud CIM credentials are unavailable.
"""

import math
from typing import Tuple

import numpy as np

__all__ = [
    "qubo_to_ising_exact",
    "ising_energy",
    "qubo_energy",
    "uniform_quantize_ising",
    "adaptive_quantize_qubo_to_ising",
    "exact_ground_state",
    "ParallelTemperingIsingSampler",
]


def qubo_to_ising_exact(q_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Convert a binary QUBO ``x^T Q x`` to an Ising model ``-0.5 s^T J s - h^T s + c``.

    Here ``s = 2x - 1`` in ``{-1, +1}^n`` and ``J`` is symmetric with zero diagonal.
    """
    qs = np.asarray(q_matrix, dtype=float)
    qs = 0.5 * (qs + qs.T)
    diag = np.diag(qs)
    off = qs - np.diag(diag)
    # -0.5 * sum_{i!=j} J_ij s_i s_j = +0.25 * sum_{i!=j} off_ij s_i s_j
    j_matrix = -0.5 * off
    h_vec = -(0.5 * diag + 0.5 * np.sum(off, axis=1))
    const = float(0.5 * np.sum(diag) + 0.25 * np.sum(off))
    return j_matrix, h_vec, const


def ising_energy(
    j_matrix: np.ndarray,
    h_vec: np.ndarray,
    spins: np.ndarray,
    const: float = 0.0,
) -> float:
    """Evaluate ``-0.5 * s^T J s - h^T s + const`` for a spin vector."""
    return float(-0.5 * (spins @ j_matrix @ spins) - (h_vec @ spins) + const)


def qubo_energy(q_matrix: np.ndarray, x_vec: np.ndarray) -> float:
    """Evaluate ``x^T Q x`` for a binary vector."""
    return float(x_vec @ q_matrix @ x_vec)


def uniform_quantize_ising(
    j_matrix: np.ndarray,
    h_vec: np.ndarray,
    bits: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Quantize Ising couplers with naive max-abs uniform scaling into ``[-qmax, qmax]``."""
    qmax = (1 << (bits - 1)) - 1
    peak = max(float(np.max(np.abs(j_matrix))), float(np.max(np.abs(h_vec))), 1e-12)
    scale = qmax / peak
    j_quant = np.round(j_matrix * scale) / scale
    h_quant = np.round(h_vec * scale) / scale
    return j_quant, h_quant, scale


def adaptive_quantize_qubo_to_ising(
    q_matrix: np.ndarray,
    bits: int = 8,
    penalty_headroom: float = 4.5,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compress over-provisioned penalty outliers before fixed-point CIM quantization.

    Sparse Lagrange penalties (e.g. 100x larger than objective weights) otherwise force
    a single large max-abs scale factor, rounding small discriminative couplers to zero.
    Outlier magnitudes above ``penalty_headroom * p85(nonzero |Q|)`` (and an algebraic row
    bound ceiling) are clipped before exact QUBO->Ising conversion, then uniformly scaled.
    """
    qs = 0.5 * (q_matrix + q_matrix.T)
    nonzero = np.abs(qs[np.abs(qs) > 1e-12])
    if nonzero.size == 0:
        j_matrix, h_vec, const = qubo_to_ising_exact(qs)
        scale = 1.0
        return j_matrix, h_vec, const, scale

    obj_scale = max(float(np.percentile(nonzero, 85)), 1e-6)
    row_obj_sum = float(np.max(np.sum(np.minimum(np.abs(qs), 2.5 * obj_scale), axis=1)))
    tight_cap = max(penalty_headroom * obj_scale, 1.05 * row_obj_sum)

    q_comp = np.where(np.abs(qs) > tight_cap, np.sign(qs) * tight_cap, qs)
    q_comp = 0.5 * (q_comp + q_comp.T)
    j_comp, h_comp, const_comp = qubo_to_ising_exact(q_comp)
    j_quant, h_quant, scale = uniform_quantize_ising(j_comp, h_comp, bits=bits)
    return j_quant, h_quant, const_comp, scale


def exact_ground_state(j_matrix: np.ndarray, h_vec: np.ndarray) -> Tuple[float, np.ndarray]:
    """Brute-force exact ground state energy and spin vector for ``len(h_vec) <= 14``."""
    n_spins = len(h_vec)
    if n_spins > 14:
        raise ValueError("exact_ground_state supports at most 14 spins")

    idx = np.arange(1 << n_spins, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n_spins, dtype=np.uint32)) & 1).astype(float)
    spins_all = 2.0 * bits - 1.0
    energies = -0.5 * np.einsum("bi,ij,bj->b", spins_all, j_matrix, spins_all) - (
        spins_all @ h_vec
    )
    best_idx = int(np.argmin(energies))
    return float(energies[best_idx]), spins_all[best_idx]


class ParallelTemperingIsingSampler:
    """Deterministic replica-exchange Ising sampler for offline CI benchmarks."""

    def __init__(
        self,
        n_replicas: int = 8,
        n_sweeps: int = 160,
        beta_min: float = 0.15,
        beta_max: float = 4.5,
        seed: int = 42,
    ) -> None:
        self.n_replicas = n_replicas
        self.n_sweeps = n_sweeps
        self.betas = np.geomspace(beta_min, beta_max, n_replicas)
        self.seed = seed

    def solve(self, j_matrix: np.ndarray, h_vec: np.ndarray) -> Tuple[np.ndarray, float]:
        """Sample low-energy spin states and return the best ``(spins, energy)`` found."""
        rng = np.random.default_rng(self.seed)
        n_spins = len(h_vec)
        replicas = rng.choice([-1.0, 1.0], size=(self.n_replicas, n_spins))
        energies = np.array([
            ising_energy(j_matrix, h_vec, replicas[r]) for r in range(self.n_replicas)
        ])
        best_idx = int(np.argmin(energies))
        best_spins = replicas[best_idx].copy()
        best_energy = float(energies[best_idx])

        for sweep in range(self.n_sweeps):
            for r_idx in range(self.n_replicas):
                beta = self.betas[r_idx]
                spins = replicas[r_idx]
                for i_spin in range(n_spins):
                    # Exclude diagonal self-coupling j_ii * s_i (since s_i^2 = 1).
                    local_field = float(
                        j_matrix[i_spin] @ spins
                        - j_matrix[i_spin, i_spin] * spins[i_spin]
                        + h_vec[i_spin]
                    )
                    delta_e = 2.0 * spins[i_spin] * local_field
                    if delta_e <= 0.0 or rng.random() < math.exp(-beta * delta_e):
                        spins[i_spin] = -spins[i_spin]
                        energies[r_idx] += delta_e
                if energies[r_idx] < best_energy:
                    best_energy = float(energies[r_idx])
                    best_spins = spins.copy()

            start = sweep % 2
            for r_idx in range(start, self.n_replicas - 1, 2):
                delta_beta = self.betas[r_idx + 1] - self.betas[r_idx]
                delta_e = energies[r_idx + 1] - energies[r_idx]
                if delta_beta * delta_e >= 0.0 or rng.random() < math.exp(delta_beta * delta_e):
                    replicas[[r_idx, r_idx + 1]] = replicas[[r_idx + 1, r_idx]]
                    energies[r_idx], energies[r_idx + 1] = energies[r_idx + 1], energies[r_idx]

        return best_spins, best_energy

    def sample(self, j_matrix: np.ndarray, h_vec: np.ndarray) -> Tuple[np.ndarray, float]:
        """Alias for ``solve`` matching sampler-style calling conventions."""
        return self.solve(j_matrix, h_vec)
