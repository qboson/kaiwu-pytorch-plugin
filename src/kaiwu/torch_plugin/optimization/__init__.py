"""Feature selection and precision optimization."""

from __future__ import annotations

from .plugin import FeatureSelectionWrapper
from .precision_audit import (
    ParallelTemperingIsingSampler,
    adaptive_quantize_qubo_to_ising,
    exact_ground_state,
    ising_energy,
    qubo_energy,
    qubo_to_ising_exact,
    uniform_quantize_ising,
)
from .qubo import QuadraticLinearSolver

__all__ = [
    "FeatureSelectionWrapper",
    "ParallelTemperingIsingSampler",
    "QuadraticLinearSolver",
    "adaptive_quantize_qubo_to_ising",
    "exact_ground_state",
    "ising_energy",
    "qubo_energy",
    "qubo_to_ising_exact",
    "uniform_quantize_ising",
]
