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
    hybrid_sampling,
    restricted_boltzmann_machine,
    sampling_baselines,
)
from .bm.dbn import UnsupervisedDBN
from .bm.equilibrium_propagation import EPConv2d, EPLinear, EquilibriumPropagation
from .bm.full_boltzmann_machine import BoltzmannMachine
from .bm.hybrid_sampling import (
    DenseBitGibbsKernel,
    ParallelTempering,
    RBMBitGibbsKernel,
    SparseBipartiteGibbsKernel,
    UnbiasedEstimate,
    as_gibbs_kernel,
    coupled_unbiased_estimate,
    gibbs_sample,
    proposal_states_from_solver,
)
from .bm.sampling_baselines import (
    LangevinSimulatedBifurcation,
    TrajectoryTempering,
    estimate_effective_temperature,
)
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
    "hybrid_sampling": hybrid_sampling,
    "sampling_baselines": sampling_baselines,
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
    "DenseBitGibbsKernel",
    "RBMBitGibbsKernel",
    "SparseBipartiteGibbsKernel",
    "ParallelTempering",
    "TrajectoryTempering",
    "LangevinSimulatedBifurcation",
    "estimate_effective_temperature",
    "UnbiasedEstimate",
    "as_gibbs_kernel",
    "coupled_unbiased_estimate",
    "gibbs_sample",
    "proposal_states_from_solver",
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
