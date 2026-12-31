# -*- coding: utf-8 -*-
"""Kaiwu-PyTorch-Plugin public API."""

import sys

from . import optimization, quantum_ai
from .bm import (
    abstract_boltzmann_machine,
    dbn,
    equilibrium_propagation,
    full_boltzmann_machine,
    gbrbm,
    restricted_boltzmann_machine,
)
from .bm.dbn import UnsupervisedDBN
from .bm.equilibrium_propagation import EPConv2d, EPLinear, EquilibriumPropagation
from .bm.full_boltzmann_machine import BoltzmannMachine
from .bm.restricted_boltzmann_machine import RestrictedBoltzmannMachine
from .optimization import FeatureSelectionWrapper, QuadraticLinearSolver, plugin, qubo
from .quantum_ai import _qdiffusion_sampling, qdeq, qdiffusion, qvae, qvae_dist_util
from .quantum_ai.qdeq import QDEQ, QDEQConfig
from .quantum_ai.qdiffusion import EnergyModel, QDiffusion, QDiffusionConfig
from .quantum_ai.qvae import QVAE
from .usage_stats import (
    enable_usage_stats,
    disable_usage_stats,
    is_usage_stats_enabled,
)

# Register public import paths and names stored in model files.
aifs = optimization
for _name, _module in {
    "abstract_boltzmann_machine": abstract_boltzmann_machine,
    "restricted_boltzmann_machine": restricted_boltzmann_machine,
    "full_boltzmann_machine": full_boltzmann_machine,
    "gbrbm": gbrbm,
    "dbn": dbn,
    "equilibrium_propagation": equilibrium_propagation,
    "qdeq": qdeq,
    "qdiffusion": qdiffusion,
    "_qdiffusion_sampling": _qdiffusion_sampling,
    "qvae": qvae,
    "qvae_dist_util": qvae_dist_util,
    "aifs": aifs,
    "aifs.plugin": plugin,
    "aifs.qubo": qubo,
}.items():
    _public_name = f"{__name__}.{_name}"
    sys.modules[_public_name] = _module
    for _value in vars(_module).values():
        if getattr(_value, "__module__", None) == _module.__name__:
            _value.__module__ = _public_name

# Checkpoints from before the AIFS rename can refer to either historical layout.
maifs = optimization
optimization.maifs = optimization
for _old_name in (f"{__name__}.maifs", f"{__name__}.optimization.maifs"):
    sys.modules.update({
        _old_name: optimization,
        f"{_old_name}.plugin": plugin,
        f"{_old_name}.qubo": qubo,
    })

# Register aliases within the grouped layout.
optimization.aifs = aifs
quantum_ai.equilibrium_propagation = equilibrium_propagation
sys.modules.update({
    f"{__name__}.optimization.aifs": aifs,
    f"{__name__}.optimization.aifs.plugin": plugin,
    f"{__name__}.optimization.aifs.qubo": qubo,
    f"{__name__}.quantum_ai.equilibrium_propagation": equilibrium_propagation,
})

__version__ = "0.4.0"

__all__ = [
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
