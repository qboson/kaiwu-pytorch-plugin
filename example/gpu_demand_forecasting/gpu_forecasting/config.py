"""Single configuration source for the KPP-native GPU demand example.

The DDA-H representation is fixed to four horizons and seven reflected Gray
bits per horizon (128 residual states, zero-residual state 64, fixed central
integer centres -16..16). These geometry values are module constants so the
encoder, model, data bundles and demo cannot silently disagree. User-tunable
model fields are limited to the hidden width and initialization scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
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
CALENDAR_FEATURES: int = 5
DEFAULT_GPU: str = "A100-P00"


def condition_dim_for_window(window: int) -> int:
    """Condition-R1 feature dimension for one window length.

    Three six-stream windows contribute ``3 * 6 * W`` features, followed by
    six active-GPU values and five calendar values.
    """
    value = int(window)
    if value < 1:
        raise ValueError("window must be positive")
    return (3 * NUM_GPU_STREAMS) * value + NUM_GPU_STREAMS + CALENDAR_FEATURES


@dataclass(frozen=True)
class GPUProfile:
    """One GPU demand stream definition."""

    name: str
    window: int

    def __post_init__(self) -> None:
        if int(self.window) < 1:
            raise ValueError("GPU profile window must be positive")

    @property
    def condition_dim(self) -> int:
        """Condition-R1 feature dimension ``18 * W + 11``."""
        return condition_dim_for_window(self.window)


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
    """Tunable conditional RBM fields; DDA-H geometry is fixed in config."""

    hidden_dim: int = HIDDEN_DIM
    init_scale: float = 0.01

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim < 1
        ):
            raise ValueError("hidden_dim must be a positive integer")
        if not math.isfinite(float(self.init_scale)) or float(self.init_scale) <= 0.0:
            raise ValueError("init_scale must be finite and positive")

    @property
    def visible_dim(self) -> int:
        """Number of visible bits: four horizons times seven Gray bits."""
        return VISIBLE_DIM


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Synthetic hourly series and causal train/validation/test origin ranges.

    An Origin ``h`` uses history through hour ``h`` and targets hours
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

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("synthetic data seed must be a non-negative integer")
        if int(self.total_hours) <= HORIZONS:
            raise ValueError("total_hours must exceed the forecast horizon")
        for name in (
            "train_start_origin",
            "train_end_origin",
            "validation_start_origin",
            "validation_end_origin",
            "test_start_origin",
            "test_end_origin",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in (
            "max_train_origins",
            "max_validation_origins",
            "max_test_origins",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.train_end_origin < self.train_start_origin:
            raise ValueError("train origin range is reversed")
        if self.validation_end_origin < self.validation_start_origin:
            raise ValueError("validation origin range is reversed")
        if self.test_end_origin < self.test_start_origin:
            raise ValueError("test origin range is reversed")
        if self.validation_start_origin <= self.train_end_origin + HORIZONS:
            raise ValueError("validation split must follow train targets with a gap")
        if self.test_start_origin <= self.validation_end_origin + HORIZONS:
            raise ValueError("test split must follow validation targets with a gap")


@dataclass(frozen=True)
class TrainingConfig:
    """CD-k training using KPP's energy-difference objective."""

    k: int = 5
    epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 0.01
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("k", "epochs", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(float(self.learning_rate)) or float(self.learning_rate) <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("training seed must be a non-negative integer")


@dataclass(frozen=True)
class SamplingConfig:
    """Default conditional block-Gibbs prediction budget."""

    n_chains: int = 16
    samples_per_chain: int = 8
    burn_in: int = 40
    thinning: int = 4
    seed: int = 123

    def __post_init__(self) -> None:
        for name in ("n_chains", "samples_per_chain", "thinning"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.burn_in, bool)
            or not isinstance(self.burn_in, int)
            or self.burn_in < 0
        ):
            raise ValueError("burn_in must be a non-negative integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("sampling seed must be a non-negative integer")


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

    def __post_init__(self) -> None:
        try:
            nodes = tuple(float(x) for x in self.nodes)
        except (TypeError, ValueError) as exc:
            raise ValueError("calibration nodes must be numeric") from exc
        if len(nodes) < 3:
            raise ValueError("calibration nodes must contain at least 3 values")
        if any(not math.isfinite(x) for x in nodes):
            raise ValueError("calibration nodes must be finite")
        if nodes[0] != 0.0 or nodes[-1] != 1.0:
            raise ValueError("calibration node endpoints must be 0 and 1")
        if any(right <= left for left, right in zip(nodes, nodes[1:])):
            raise ValueError("calibration nodes must be strictly increasing")
        if not math.isfinite(float(self.shrinkage)) or not 0.0 <= float(self.shrinkage) <= 1.0:
            raise ValueError("calibration shrinkage must lie in [0, 1]")
        if (
            isinstance(self.min_fit_pits, bool)
            or not isinstance(self.min_fit_pits, int)
            or self.min_fit_pits < 1
        ):
            raise ValueError("min_fit_pits must be a positive integer")
        if not math.isfinite(float(self.mass_atol)) or float(self.mass_atol) <= 0.0:
            raise ValueError("mass_atol must be finite and positive")
        if (
            isinstance(self.pit_coincidence_ulps, bool)
            or not isinstance(self.pit_coincidence_ulps, int)
            or self.pit_coincidence_ulps < 0
        ):
            raise ValueError("pit_coincidence_ulps must be a non-negative integer")


@dataclass(frozen=True)
class Config:
    """All user-facing defaults for the synthetic example."""

    gpu: str = DEFAULT_GPU
    model: ModelConfig = field(default_factory=ModelConfig)
    data: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def __post_init__(self) -> None:
        if self.gpu not in GPU_PROFILES:
            raise ValueError(f"Unknown GPU profile: {self.gpu!r}")

    @property
    def profile(self) -> GPUProfile:
        """Selected GPU profile for the demo."""
        return GPU_PROFILES[self.gpu]

    @property
    def condition_dim(self) -> int:
        """Condition dimension implied by the selected profile."""
        return self.profile.condition_dim


DEFAULT_CONFIG = Config()
