"""Single configuration source for the KPP-native GPU demand example.

The module defines the fixed DDA-H geometry, authoritative GPU profiles and
Condition-R1 dimensions, frozen origin partitions, and independent training
and prediction backend configurations. Default sampling and training budgets
follow the customer research protocol; callers may explicitly override limits
for bounded validation runs and should report those overrides.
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
SA_N_SPINS: int = VISIBLE_DIM + HIDDEN_DIM + 1

# Frozen data protocol constants (customer software 1.2.3).
BIN_SECONDS: int = 3600
CALENDAR_ANCHOR: str = "2024-03-01 00:00:00"
TRAIN_ORIGIN_RANGE: Tuple[int, int] = (47, 3086)
VALIDATION_ORIGIN_RANGE: Tuple[int, int] = (3091, 3748)
REUSED_PRIMARY_ORIGIN_RANGE: Tuple[int, int] = (3549, 3748)
QAC_FIT_ORIGIN_RANGE: Tuple[int, int] = (3091, 3417)
QAC_EMBARGO_ORIGIN_RANGE: Tuple[int, int] = (3418, 3421)
ASSESSMENT_ORIGIN_RANGE: Tuple[int, int] = (3422, 3748)
TEST_ORIGIN_RANGE: Tuple[int, int] = (3753, 4412)

# Frozen training and sampling defaults.
DEFAULT_TRAIN_K: int = 5
DEFAULT_TRAIN_EPOCHS: int = 10
DEFAULT_TRAIN_BATCH_SIZE: int = 32
DEFAULT_TRAIN_LEARNING_RATE: float = 0.01
DEFAULT_TRAIN_SEED: int = 42
DEFAULT_SA_STRATEGY: str = "SA256_N32_VISIBLE_RB"
DEFAULT_GIBBS_CHAINS: int = 32
DEFAULT_GIBBS_SAMPLES_PER_CHAIN: int = 64
DEFAULT_GIBBS_BURN_IN: int = 200
DEFAULT_GIBBS_THINNING: int = 10
DEFAULT_SAMPLING_SEED: int = 42
DEFAULT_SA_CALLS_PER_ORIGIN: int = 64
DEFAULT_SA_SAMPLES_PER_CALL: int = 32


def condition_dim_for_window(window: int) -> int:
    """Return the Condition-R1 feature dimension for one history window.

    Args:
        window (int): Number of historical hours in each of the three
            six-stream window blocks.

    Returns:
        int: Feature dimension ``18 * window + 11``.

    Raises:
        ValueError: If ``window`` is not a positive integer.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    return (3 * NUM_GPU_STREAMS) * window + NUM_GPU_STREAMS + CALENDAR_FEATURES


@dataclass(frozen=True)
class GPUProfile:
    """Definition of one canonical GPU demand stream.

    Attributes:
        name (str): Canonical stream name stored in datasets and results.
        window (int): Historical condition window ``W`` in hours.
        raw_label (str): GPU label used by the raw job CSV.
        short_label (str): Short device alias accepted in job tables and views.
    """

    name: str
    window: int
    raw_label: str
    short_label: str

    def __post_init__(self) -> None:
        """Validate that the window is positive and both GPU labels are non-empty."""
        if int(self.window) < 1:
            raise ValueError("GPU profile window must be positive")
        if not str(self.raw_label).strip() or not str(self.short_label).strip():
            raise ValueError("GPU labels must be non-empty strings")

    @property
    def condition_dim(self) -> int:
        """Return the Condition-R1 feature dimension ``18 * W + 11``."""
        return condition_dim_for_window(int(self.window))


GPU_PROFILES = {
    "A10-P01": GPUProfile("A10-P01", 24, "A10", "A10"),
    "A100-P00": GPUProfile("A100-P00", 12, "A100-SXM4-80GB", "A100"),
    "A800-P00": GPUProfile("A800-P00", 12, "A800-SXM4-80GB", "A800"),
    "GPU1-P00": GPUProfile("GPU1-P00", 12, "GPU-series-1", "GPU1"),
    "GPU2-P01": GPUProfile("GPU2-P01", 24, "GPU-series-2", "GPU2"),
    "H800-P00": GPUProfile("H800-P00", 12, "H800", "H800"),
}
GPU_ORDER: Tuple[str, ...] = (
    "A10-P01",
    "A100-P00",
    "A800-P00",
    "GPU1-P00",
    "GPU2-P01",
    "H800-P00",
)
GPU_RAW_LABEL = {name: GPU_PROFILES[name].raw_label for name in GPU_ORDER}
GPU_SHORT_LABEL = {name: GPU_PROFILES[name].short_label for name in GPU_ORDER}
GPU_SOURCE_LABEL = {
    alias: name
    for name in GPU_ORDER
    for alias in (GPU_PROFILES[name].raw_label, GPU_PROFILES[name].short_label)
}


@dataclass(frozen=True)
class ModelConfig:
    """Tunable conditional RBM fields; DDA-H geometry is fixed in config."""

    hidden_dim: int = HIDDEN_DIM
    init_scale: float = 0.01

    def __post_init__(self) -> None:
        """Validate hidden width and initialization scale."""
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
        """Return the number of visible bits (four horizons times seven bits)."""
        return VISIBLE_DIM


def _validate_origin_range(name: str, value: Tuple[int, int]) -> None:
    """Validate that an inclusive ``(start, end)`` origin range is well formed."""
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(f"{name} must be a (start, end) tuple")
    start, end = value
    for item in (start, end):
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{name} must contain non-negative integers")
    if end < start:
        raise ValueError(f"{name} start must not exceed end")


@dataclass(frozen=True)
class DataConfig:
    """Authoritative data binning and causal origin partitions.

    Origin ranges are inclusive hour indices. Gaps between Train/Validation
    and Validation/Test prevent target overlap. QAC Fit and Assessment are
    both contained in Validation, separated by the embargo, and must satisfy
    ``assessment_start > fit_end + HORIZONS`` so their forecast target hours
    cannot overlap.
    """

    bin_seconds: int = BIN_SECONDS
    calendar_anchor: str = CALENDAR_ANCHOR
    train_origins: Tuple[int, int] = TRAIN_ORIGIN_RANGE
    validation_origins: Tuple[int, int] = VALIDATION_ORIGIN_RANGE
    qac_fit_origins: Tuple[int, int] = QAC_FIT_ORIGIN_RANGE
    qac_embargo_origins: Tuple[int, int] = QAC_EMBARGO_ORIGIN_RANGE
    assessment_origins: Tuple[int, int] = ASSESSMENT_ORIGIN_RANGE
    test_origins: Tuple[int, int] = TEST_ORIGIN_RANGE

    def __post_init__(self) -> None:
        """Validate ranges, split target gaps, and QAC Fit/Assessment isolation."""
        if (
            isinstance(self.bin_seconds, bool)
            or not isinstance(self.bin_seconds, int)
            or self.bin_seconds < 1
        ):
            raise ValueError("bin_seconds must be a positive integer")
        if not isinstance(self.calendar_anchor, str) or not self.calendar_anchor:
            raise ValueError("calendar_anchor must be a non-empty timestamp string")
        ranges = {
            "train_origins": self.train_origins,
            "validation_origins": self.validation_origins,
            "qac_fit_origins": self.qac_fit_origins,
            "qac_embargo_origins": self.qac_embargo_origins,
            "assessment_origins": self.assessment_origins,
            "test_origins": self.test_origins,
        }
        for name, value in ranges.items():
            _validate_origin_range(name, value)
        if self.validation_origins[0] <= self.train_origins[1] + HORIZONS:
            raise ValueError("validation split must follow train targets with a gap")
        if self.test_origins[0] <= self.validation_origins[1] + HORIZONS:
            raise ValueError("test split must follow validation targets with a gap")
        if not (
            self.validation_origins[0]
            <= self.qac_fit_origins[0]
            <= self.qac_fit_origins[1]
            < self.qac_embargo_origins[0]
            <= self.qac_embargo_origins[1]
            < self.assessment_origins[0]
            <= self.assessment_origins[1]
            <= self.validation_origins[1]
        ):
            raise ValueError(
                "QAC Fit, embargo, Assessment must lie in Validation in that order"
            )
        if self.assessment_origins[0] <= self.qac_fit_origins[1] + HORIZONS:
            raise ValueError(
                "QAC Assessment origins must start after QAC Fit targets "
                f"(assessment_start > fit_end + {HORIZONS})"
            )


@dataclass(frozen=True)
class TrainingConfig:
    """Training backend and optimization settings.

    ``backend`` selects Gibbs CD-k or SA Visible-RB negative phases; the
    prediction backend is configured independently in ``SamplingConfig``.
    """

    backend: str = "gibbs"
    k: int = DEFAULT_TRAIN_K
    epochs: int = DEFAULT_TRAIN_EPOCHS
    batch_size: int = DEFAULT_TRAIN_BATCH_SIZE
    learning_rate: float = DEFAULT_TRAIN_LEARNING_RATE
    seed: int = DEFAULT_TRAIN_SEED
    sa_strategy: str = DEFAULT_SA_STRATEGY

    def __post_init__(self) -> None:
        """Validate training backend, optimizer fields, seed, and strategy name."""
        if self.backend not in ("gibbs", "sa"):
            raise ValueError("training backend must be 'gibbs' or 'sa'")
        for name in ("k", "epochs", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(float(self.learning_rate)) or float(self.learning_rate) <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("training seed must be a non-negative integer")
        if not isinstance(self.sa_strategy, str) or not self.sa_strategy.strip():
            raise ValueError("sa_strategy must be a non-empty string")


@dataclass(frozen=True)
class GibbsSamplingConfig:
    """Conditional block-Gibbs prediction budget and chain settings."""

    n_chains: int = DEFAULT_GIBBS_CHAINS
    samples_per_chain: int = DEFAULT_GIBBS_SAMPLES_PER_CHAIN
    burn_in: int = DEFAULT_GIBBS_BURN_IN
    thinning: int = DEFAULT_GIBBS_THINNING

    def __post_init__(self) -> None:
        """Validate chain count, retained samples, thinning, and burn-in."""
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

    @property
    def total_samples(self) -> int:
        """Return ``n_chains * samples_per_chain``."""
        return int(self.n_chains) * int(self.samples_per_chain)

    @property
    def is_default_protocol(self) -> bool:
        """Return whether the settings equal the frozen customer defaults."""
        return (
            self.n_chains == DEFAULT_GIBBS_CHAINS
            and self.samples_per_chain == DEFAULT_GIBBS_SAMPLES_PER_CHAIN
            and self.burn_in == DEFAULT_GIBBS_BURN_IN
            and self.thinning == DEFAULT_GIBBS_THINNING
        )


@dataclass(frozen=True)
class SAConfig:
    """Frozen Kaiwu SDK 1.4.4 simulated-annealing sampler configuration.

    Single-call solver parameters and sample count are fixed to the customer
    1.2.3 research protocol. ``calls_per_origin`` defaults to the frozen 64
    prediction calls; callers may explicitly reduce it for bounded validation
    runs, and result metadata records that override.
    """

    initial_temperature: float = 1.0
    alpha: float = 0.5
    cutoff_temperature: float = 0.50000000005
    iterations_per_t: int = 256
    size_limit: int = 32
    process_num: int = 32
    samples_per_call: int = DEFAULT_SA_SAMPLES_PER_CALL
    calls_per_origin: int = DEFAULT_SA_CALLS_PER_ORIGIN
    n_spins: int = SA_N_SPINS
    flag_evolution_history: bool = False
    verbose: bool = False

    def __post_init__(self) -> None:
        """Enforce frozen SA solver parameters and validate prediction calls."""
        expected = {
            "initial_temperature": 1.0,
            "alpha": 0.5,
            "cutoff_temperature": 0.50000000005,
            "iterations_per_t": 256,
            "size_limit": 32,
            "process_num": 32,
            "samples_per_call": DEFAULT_SA_SAMPLES_PER_CALL,
            "n_spins": SA_N_SPINS,
            "flag_evolution_history": False,
            "verbose": False,
        }
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(
                    f"Frozen Kaiwu SA protocol requires {name}={value!r}, "
                    f"got {getattr(self, name)!r}"
                )
        if (
            isinstance(self.calls_per_origin, bool)
            or not isinstance(self.calls_per_origin, int)
            or self.calls_per_origin < 1
        ):
            raise ValueError("calls_per_origin must be a positive integer")

    @property
    def samples_per_origin(self) -> int:
        """Return ``calls_per_origin * samples_per_call``."""
        return int(self.calls_per_origin) * int(self.samples_per_call)

    @property
    def is_default_budget(self) -> bool:
        """Return whether prediction uses the frozen 64-call budget."""
        return self.calls_per_origin == DEFAULT_SA_CALLS_PER_ORIGIN


@dataclass(frozen=True)
class SamplingConfig:
    """Prediction backend selection and its independent sampler settings."""

    backend: str = "gibbs"
    seed: int = DEFAULT_SAMPLING_SEED
    gibbs: GibbsSamplingConfig = field(default_factory=GibbsSamplingConfig)
    sa: SAConfig = field(default_factory=SAConfig)

    def __post_init__(self) -> None:
        """Validate prediction backend and non-negative sampling seed."""
        if self.backend not in ("gibbs", "sa"):
            raise ValueError("prediction backend must be 'gibbs' or 'sa'")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("sampling seed must be a non-negative integer")

    @property
    def total_samples(self) -> int:
        """Return the configured total sample count per origin."""
        if self.backend == "gibbs":
            return self.gibbs.total_samples
        return self.sa.samples_per_origin

    @property
    def is_frozen_protocol(self) -> bool:
        """Return whether the selected backend equals its frozen defaults."""
        if self.backend == "gibbs":
            return self.gibbs.is_default_protocol
        return self.sa.is_default_budget


@dataclass(frozen=True)
class CalibrationConfig:
    """Compact QAC_V1 marginal calibration configuration."""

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
    min_fit_pits: int = 1000
    mass_atol: float = 1e-12
    pit_coincidence_ulps: int = 64

    def __post_init__(self) -> None:
        """Validate calibration nodes, shrinkage, mass tolerance, and PIT settings."""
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
    """Complete user-facing configuration for the GPU demand example."""

    gpu: str = DEFAULT_GPU
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def __post_init__(self) -> None:
        """Validate that the selected GPU profile exists."""
        if self.gpu not in GPU_PROFILES:
            raise ValueError(f"Unknown GPU profile: {self.gpu!r}")

    @property
    def profile(self) -> GPUProfile:
        """Return the selected GPU profile."""
        return GPU_PROFILES[self.gpu]

    @property
    def condition_dim(self) -> int:
        """Return the Condition-R1 feature dimension of the selected profile."""
        return self.profile.condition_dim


DEFAULT_CONFIG = Config()
