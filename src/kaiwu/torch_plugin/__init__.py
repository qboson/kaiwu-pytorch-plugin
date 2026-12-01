# -*- coding: utf-8 -*-
"""Kaiwu-PyTorch-Plugin public API."""

from .ais import (
    AISResult,
    estimate_log_likelihood,
    estimate_log_z_ais,
    exact_log_z,
    free_energy,
)
from .dbn import UnsupervisedDBN
from .equilibrium_propagation import EPConv2d, EPLinear, EquilibriumPropagation
from .full_boltzmann_machine import BoltzmannMachine
from .maifs import FeatureSelectionWrapper, QuadraticLinearSolver
from .qdeq import QDEQ, QDEQConfig
from .qdiffusion import EnergyModel, QDiffusion, QDiffusionConfig
from .qvae import QVAE
from .restricted_boltzmann_machine import RestrictedBoltzmannMachine

from .usage_stats import (
    enable_usage_stats,
    disable_usage_stats,
    is_usage_stats_enabled,
)

__version__ = "0.4.0"

__all__ = [
    "AISResult",
    "estimate_log_likelihood",
    "estimate_log_z_ais",
    "exact_log_z",
    "free_energy",
    "RestrictedBoltzmannMachine",
    "BoltzmannMachine",
    "EnergyModel",
    "QVAE",
    "UnsupervisedDBN",
    "QDEQ",
    "QDEQConfig",
    "EquilibriumPropagation",
    "EPLinear",
    "EPConv2d",
    "QDiffusion",
    "QDiffusionConfig",
    "FeatureSelectionWrapper",
    "QuadraticLinearSolver",
    "enable_usage_stats",
    "disable_usage_stats",
    "is_usage_stats_enabled",
]