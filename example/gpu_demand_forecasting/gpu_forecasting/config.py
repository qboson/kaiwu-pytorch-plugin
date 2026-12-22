"""Single configuration source for the KPP-native GPU demand example."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

HORIZONS: int = 4
BITS_PER_HORIZON: int = 7
VISIBLE_DIM: int = HORIZONS * BITS_PER_HORIZON
HIDDEN_DIM: int = 8
STATES_PER_HORIZON: int = 1 << BITS_PER_HORIZON
ZERO_STATE: int = STATES_PER_HORIZON // 2
NEGATIVE_STATES: int = ZERO_STATE
POSITIVE_STATES: int = STATES_PER_HORIZON - ZERO_STATE - 1
FIXED_CENTER_RADIUS: int = 16
NUM_GPU_STREAMS: int = 6
DEFAULT_GPU: str = "A100-P00"


@dataclass(frozen=True)
class GPUProfile:
    """One GPU demand stream definition.

    The condition vector stores three windows of six GPU streams plus six
    active-GPU values and five calendar values:
    ``[submitted_gcu(W*6), submitted_count(W*6), target_demand(W*6),
    active_gcu(6), calendar(5)]``.
    """

    name: str
    window: int

    @property
    def condition_dim(self) -> int:
        """Condition-R1 feature dimension ``18 * W + 11``."""
        return 18 * int(self.window) + 11


GPU_PROFILES = {
    "A10-P01": GPUProfile("A10-P01", 24),
    "A100-P00": GPUProfile("A100-P00", 12),
    "A800-P00": GPUProfile("A800-P00", 12),
    "GPU1-P00": GPUProfile("GPU1-P00", 12),
    "GPU2-P01": GPUProfile("GPU2-P01", 24),
    "H800-P00": GPUProfile("H800-P00", 12),
}
GPU_ORDER: Tuple[str, ...] = (
    "A10-P01",
    "A100-P00",
    "A800-P00",
    "GPU1-P00",
    "GPU2-P01",
    "H800-P00",
)


@dataclass(frozen=True)
class ModelConfig:
    """Conditional RBM dimensions and initialization."""

    horizons: int = HORIZONS
    bits_per_horizon: int = BITS_PER_HORIZON
    hidden_dim: int = HIDDEN_DIM
    states_per_horizon: int = STATES_PER_HORIZON
    zero_state: int = ZERO_STATE
    fixed_center_radius: int = FIXED_CENTER_RADIUS
    init_scale: float = 0.01

    @property
    def visible_dim(self) -> int:
        """Number of visible bits: four horizons times seven Gray bits."""
        return int(self.horizons) * int(self.bits_per_horizon)


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Synthetic hourly series and causal train/validation/test origin ranges.

    An Origin ``h`` uses the history through hour ``h`` and targets hours
    ``h+1..h+horizons``. The gaps between split Origin ranges exceed the
    four-hour target span and prevent future labels from leaking into another
    split. Validation is used only for optional calibration fitting; test is
    used only for final reporting.
    """

    seed: int = 20261222
    total_hours: int = 480
    train_start_origin: int = 24
    train_end_origin: int = 275
    validation_start_origin: int = 284
    validation_end_origin: int = 371
    test_start_origin: int = 380
    test_end_origin: int = 467
    max_train_origins: int = 256
    max_validation_origins: int = 32
    max_test_origins: int = 16


@dataclass(frozen=True)
class TrainingConfig:
    """CD-k training using KPP's energy-difference objective."""

    k: int = 5
    epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 0.01
    seed: int = 42


@dataclass(frozen=True)
class SamplingConfig:
    """Default conditional block-Gibbs prediction budget."""

    n_chains: int = 16
    samples_per_chain: int = 8
    burn_in: int = 40
    thinning: int = 4
    seed: int = 123


@dataclass(frozen=True)
class CalibrationConfig:
    """Compact QAC_V1 configuration for optional marginal calibration."""

    nodes: Tuple[float, ...] = (
        0.00,
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        1.00,
    )
    shrinkage: float = 0.50
    min_fit_pits: int = 64
    mass_atol: float = 1e-12
    pit_coincidence_ulps: int = 64


@dataclass(frozen=True)
class Config:
    """All user-facing defaults for the synthetic example."""

    gpu: str = DEFAULT_GPU
    model: ModelConfig = field(default_factory=ModelConfig)
    data: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    @property
    def profile(self) -> GPUProfile:
        """Selected GPU profile for the demo."""
        if self.gpu not in GPU_PROFILES:
            raise ValueError(f"Unknown GPU profile: {self.gpu!r}")
        return GPU_PROFILES[self.gpu]

    @property
    def condition_dim(self) -> int:
        """Condition dimension implied by the selected profile."""
        return self.profile.condition_dim


DEFAULT_CONFIG = Config()
