"""KPP-native probabilistic time-series forecasting example.

Re-exports the public configuration dataclasses, the KPP-derived
``ConditionalRBM`` model, and the DDA-H ``DDAHCodec`` helper. Importing this
package does not construct a solver, request a license, or read data files.
"""

from .config import (
    DEFAULT_CONFIG,
    GPU_ORDER,
    GPU_PROFILES,
    CalibrationConfig,
    Config,
    DataConfig,
    GibbsSamplingConfig,
    GPUProfile,
    ModelConfig,
    SAConfig,
    SamplingConfig,
    TrainingConfig,
)
from .model import ConditionalRBM
from .utils import DDAHCodec

__all__ = [
    "CalibrationConfig",
    "ConditionalRBM",
    "Config",
    "DDAHCodec",
    "DEFAULT_CONFIG",
    "DataConfig",
    "GPUProfile",
    "GPU_PROFILES",
    "GPU_ORDER",
    "GibbsSamplingConfig",
    "ModelConfig",
    "SAConfig",
    "SamplingConfig",
    "TrainingConfig",
]
