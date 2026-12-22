"""Synthetic GPU-demand data, conditions and causal time splits.

No external files are read. The generator creates six synthetic hourly GPU
streams with workload-like variation; condition vectors use the Condition-R1
feature layout::

    [submitted_gcu(W*6), submitted_count(W*6), target_demand(W*6),
     active_gcu(6), calendar(5)]

A scaler and the DDA-H codec are fitted on training origins only. Validation
origins are reserved for optional calibration fitting, and test origins are
used only for final reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .config import (
    Config,
    DEFAULT_CONFIG,
    GPU_ORDER,
    GPUProfile,
    HORIZONS,
    NUM_GPU_STREAMS,
    SyntheticDataConfig,
    VISIBLE_DIM,
    condition_dim_for_window,
)
from .encoding import DDAHCodec, construct_ddah


class DataError(RuntimeError):
    """Invalid synthetic data, condition, origin or split configuration."""


@dataclass(frozen=True)
class SyntheticSeries:
    """Hourly synthetic arrays for all GPU streams."""

    target: np.ndarray
    submitted_gcu: np.ndarray
    submitted_count: np.ndarray
    active_gcu: np.ndarray
    calendar: np.ndarray
    gpu_order: Tuple[str, ...] = GPU_ORDER


def generate_synthetic_hourly(
    config: SyntheticDataConfig | None = None, *, seed: int | None = None
) -> SyntheticSeries:
    """Generate deterministic hourly synthetic GPU demand and workload data.

    The series includes a periodic workload component, smooth-ish random
    workload noise and level changes. The spread is deliberately wide enough
    for the DDA-H tail states (fixed support requirement) while remaining a
    synthetic software demonstration, not a model of real GPU telemetry.
    """
    cfg = config or SyntheticDataConfig()
    n_hours = int(cfg.total_hours)
    if n_hours < 20:
        raise DataError("total_hours is too small for a synthetic series")
    rng = np.random.default_rng(int(cfg.seed if seed is None else seed))
    t = np.arange(n_hours, dtype=np.float64)
    n_gpus = len(GPU_ORDER)
    target = np.empty((n_hours, n_gpus), dtype=np.float64)
    submitted_gcu = np.empty_like(target)
    submitted_count = np.empty_like(target)
    active_gcu = np.empty_like(target)

    for gpu_index in range(n_gpus):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        base = 220.0 + 18.0 * gpu_index
        trend = rng.uniform(0.01, 0.04) * t
        daily = rng.uniform(25.0, 40.0) * np.sin(2.0 * np.pi * t / 24.0 + phase)
        # Alternating level blocks introduce multi-hour ramp changes. Combined
        # with AR(1) noise this guarantees broad positive/negative residuals for
        # the fixed DDA-H tail construction over the default train range.
        block_length = 17 + gpu_index
        block_sign = np.where(
            ((t + gpu_index * 3) // block_length).astype(np.int64) % 2 == 0,
            1.0,
            -1.0,
        )
        level_shift = 95.0 * block_sign
        noise = np.zeros(n_hours, dtype=np.float64)
        innovations = rng.normal(0.0, 42.0, size=n_hours)
        for hour in range(1, n_hours):
            noise[hour] = 0.15 * noise[hour - 1] + innovations[hour]
        demand = np.maximum(0.0, base + trend + daily + level_shift + noise)
        target[:, gpu_index] = demand

        multiplier = rng.uniform(0.65, 0.95, size=n_hours)
        submitted_gcu[:, gpu_index] = np.maximum(
            0.0, demand * multiplier + rng.normal(0.0, 16.0, size=n_hours)
        )
        submitted_count[:, gpu_index] = np.maximum(
            0.0, np.round(demand / 8.0 + rng.normal(0.0, 2.5, size=n_hours))
        )
        active_gcu[:, gpu_index] = np.maximum(
            0.0,
            demand * rng.uniform(0.50, 0.85, size=n_hours)
            + rng.normal(0.0, 10.0, size=n_hours),
        )

    hour = np.mod(t, 24.0)
    day = np.mod(np.floor(t / 24.0), 7.0)
    calendar = np.column_stack(
        [
            np.sin(2.0 * np.pi * hour / 24.0),
            np.cos(2.0 * np.pi * hour / 24.0),
            np.sin(2.0 * np.pi * day / 7.0),
            np.cos(2.0 * np.pi * day / 7.0),
            (day >= 5.0).astype(np.float64),
        ]
    )
    return SyntheticSeries(
        target=target,
        submitted_gcu=submitted_gcu,
        submitted_count=submitted_count,
        active_gcu=active_gcu,
        calendar=calendar,
        gpu_order=GPU_ORDER,
    )


def build_condition(
    series: SyntheticSeries,
    origin: int,
    gpu_name: str,
    window: int,
) -> np.ndarray:
    """Build one raw Condition-R1 vector of length ``18 * window + 11``."""
    if gpu_name not in GPU_ORDER:
        raise DataError(f"Unknown GPU name: {gpu_name!r}")
    gpu_index = GPU_ORDER.index(gpu_name)
    hour = int(origin)
    start = hour - int(window) + 1
    if start < 0 or hour >= series.target.shape[0]:
        raise DataError("Origin is outside the series or lacks window history")
    if hour + HORIZONS >= series.target.shape[0]:
        raise DataError("Origin leaves no room for all forecast horizons")
    return np.concatenate(
        [
            series.submitted_gcu[start : hour + 1, :].ravel(),
            series.submitted_count[start : hour + 1, :].ravel(),
            series.target[start : hour + 1, :].ravel(),
            series.active_gcu[hour, :],
            series.calendar[hour, :],
        ]
    ).astype(np.float64)


class ConditionPreprocessor:
    """Condition-R1 feature standardization fitted on training origins only."""

    def __init__(self, window: int):
        self.window = int(window)
        self.condition_dim = condition_dim_for_window(self.window)
        self.window_means = None
        self.window_stds = None
        self.count_means = None
        self.count_stds = None
        self.target_means = None
        self.target_stds = None
        self.active_means = None
        self.active_stds = None

    @property
    def bw(self) -> int:
        return self.window * NUM_GPU_STREAMS

    @staticmethod
    def _mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.asarray(values, dtype=np.float64).mean(axis=0)
        std = np.asarray(values, dtype=np.float64).std(axis=0)
        return mean, np.where(std < 1e-6, 1.0, std)

    def fit(self, conditions: np.ndarray) -> "ConditionPreprocessor":
        """Fit moments from a ``[N, condition_dim]`` training matrix."""
        values = np.asarray(conditions, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.condition_dim:
            raise DataError(
                f"conditions shape must be [N,{self.condition_dim}], got {values.shape}"
            )
        if values.shape[0] < 1 or not np.all(np.isfinite(values)):
            raise DataError("training conditions are empty or contain non-finite values")
        bw = self.bw
        self.window_means, self.window_stds = self._mean_std(
            np.log1p(np.maximum(values[:, :bw], 0.0))
        )
        self.count_means, self.count_stds = self._mean_std(values[:, bw : 2 * bw])
        self.target_means, self.target_stds = self._mean_std(
            np.log1p(np.maximum(values[:, 2 * bw : 3 * bw], 0.0))
        )
        self.active_means, self.active_stds = self._mean_std(
            np.log1p(np.maximum(values[:, 3 * bw : 3 * bw + NUM_GPU_STREAMS], 0.0))
        )
        return self

    def transform(self, conditions: np.ndarray) -> np.ndarray:
        """Transform one or many raw conditions using training-fitted moments."""
        if self.window_means is None:
            raise DataError("ConditionPreprocessor must be fitted before transform")
        values = np.asarray(conditions, dtype=np.float64)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.condition_dim:
            raise DataError(
                f"condition shape must be [N,{self.condition_dim}], got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise DataError("condition contains non-finite values")
        bw = self.bw
        result = np.zeros_like(values, dtype=np.float64)
        result[:, :bw] = (
            np.log1p(np.maximum(values[:, :bw], 0.0)) - self.window_means
        ) / self.window_stds
        result[:, bw : 2 * bw] = (
            values[:, bw : 2 * bw] - self.count_means
        ) / self.count_stds
        result[:, 2 * bw : 3 * bw] = (
            np.log1p(np.maximum(values[:, 2 * bw : 3 * bw], 0.0)) - self.target_means
        ) / self.target_stds
        result[:, 3 * bw : 3 * bw + NUM_GPU_STREAMS] = (
            np.log1p(np.maximum(values[:, 3 * bw : 3 * bw + NUM_GPU_STREAMS], 0.0))
            - self.active_means
        ) / self.active_stds
        result[:, 3 * bw + NUM_GPU_STREAMS :] = values[
            :, 3 * bw + NUM_GPU_STREAMS :
        ]
        return result[0] if single else result


@dataclass
class OriginBundle:
    """Origins, transformed conditions, anchors and targets for one split."""

    gpu: str
    origins: np.ndarray
    conditions: np.ndarray
    anchors: np.ndarray
    targets: np.ndarray
    bits: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.origins = np.asarray(self.origins, dtype=np.int64).reshape(-1)
        self.conditions = np.asarray(self.conditions, dtype=np.float64)
        self.anchors = np.asarray(self.anchors, dtype=np.float64).reshape(-1)
        self.targets = np.asarray(self.targets, dtype=np.float64)
        count = self.origins.size
        if self.conditions.shape[0] != count:
            raise DataError("conditions row count does not match origins")
        if self.anchors.size != count:
            raise DataError("anchors length does not match origins")
        if self.targets.shape != (count, HORIZONS):
            raise DataError(f"targets shape must be [{count},{HORIZONS}]")
        if self.bits is not None:
            self.bits = np.asarray(self.bits, dtype=np.float32)
            if self.bits.shape != (count, VISIBLE_DIM):
                raise DataError(f"bits shape must be [{count},{VISIBLE_DIM}]")

    @property
    def residuals(self) -> np.ndarray:
        return self.targets - self.anchors[:, None]


def build_origin_bundle(
    series: SyntheticSeries,
    profile: GPUProfile,
    origins: np.ndarray,
    preprocessor: ConditionPreprocessor,
    codec: DDAHCodec | None = None,
) -> OriginBundle:
    """Assemble one split from a synthetic series and train-fitted transforms."""
    if profile.window != preprocessor.window:
        raise DataError("profile window and preprocessor window differ")
    gpu_index = GPU_ORDER.index(profile.name)
    origin_array = np.asarray(origins, dtype=np.int64).reshape(-1)
    n_hours = series.target.shape[0]
    if origin_array.size < 1:
        raise DataError("origin list is empty")
    if np.any(origin_array < max(0, profile.window - 1)):
        raise DataError("origin lacks sufficient condition history")
    if np.any(origin_array + HORIZONS >= n_hours):
        raise DataError("origin and forecast horizon exceed series length")
    raw_conditions = np.stack(
        [
            build_condition(series, int(origin), profile.name, profile.window)
            for origin in origin_array
        ],
        axis=0,
    )
    conditions = preprocessor.transform(raw_conditions)
    if conditions.shape != (origin_array.size, profile.condition_dim):
        raise DataError("condition dimension does not match profile")
    targets = series.target[
        origin_array[:, None] + np.arange(1, HORIZONS + 1)[None, :],
        gpu_index,
    ]
    anchors = series.target[origin_array, gpu_index]
    bits = None
    if codec is not None:
        bits = codec.encode_residuals(targets - anchors[:, None])["bits"]
    return OriginBundle(
        gpu=profile.name,
        origins=origin_array,
        conditions=conditions,
        anchors=anchors,
        targets=targets,
        bits=bits,
    )


@dataclass(frozen=True)
class PreparedSyntheticData:
    """All synthetic splits with transforms fitted on training data only."""

    series: SyntheticSeries
    profile: GPUProfile
    codec: DDAHCodec
    preprocessor: ConditionPreprocessor
    train: OriginBundle
    validation: OriginBundle
    test: OriginBundle


def _subsample_origins(start: int, end: int, limit: int | None) -> np.ndarray:
    if end < start:
        raise DataError("split origin range is reversed")
    all_origins = np.arange(int(start), int(end) + 1, dtype=np.int64)
    if limit is None or int(limit) <= 0 or all_origins.size <= int(limit):
        return all_origins
    positions = np.round(np.linspace(0, all_origins.size - 1, int(limit))).astype(np.int64)
    return np.unique(all_origins[positions])


def _validate_splits(cfg: SyntheticDataConfig, profile: GPUProfile) -> None:
    min_origin = max(int(profile.window) - 1, 0)
    max_origin = int(cfg.total_hours) - HORIZONS - 1
    ranges = (
        ("train", cfg.train_start_origin, cfg.train_end_origin),
        ("validation", cfg.validation_start_origin, cfg.validation_end_origin),
        ("test", cfg.test_start_origin, cfg.test_end_origin),
    )
    for name, start, end in ranges:
        if start < min_origin or end > max_origin or end < start:
            raise DataError(
                f"{name} origin range [{start},{end}] is outside "
                f"[{min_origin},{max_origin}] for window={profile.window}"
            )
    if cfg.validation_start_origin <= cfg.train_end_origin + HORIZONS:
        raise DataError("validation split must follow train targets with a gap")
    if cfg.test_start_origin <= cfg.validation_end_origin + HORIZONS:
        raise DataError("test split must follow validation targets with a gap")


def prepare_synthetic_data(
    config: Config = DEFAULT_CONFIG,
    *,
    train_limit: int | None = None,
    validation_limit: int | None = None,
    test_limit: int | None = None,
) -> PreparedSyntheticData:
    """Generate synthetic series and causally split/origin preparation."""
    cfg = config.data
    profile = config.profile
    _validate_splits(cfg, profile)
    series = generate_synthetic_hourly(cfg)
    train_origins = _subsample_origins(
        cfg.train_start_origin,
        cfg.train_end_origin,
        cfg.max_train_origins if train_limit is None else train_limit,
    )
    validation_origins = _subsample_origins(
        cfg.validation_start_origin,
        cfg.validation_end_origin,
        cfg.max_validation_origins if validation_limit is None else validation_limit,
    )
    test_origins = _subsample_origins(
        cfg.test_start_origin,
        cfg.test_end_origin,
        cfg.max_test_origins if test_limit is None else test_limit,
    )

    raw_train_conditions = np.stack(
        [
            build_condition(series, int(origin), profile.name, profile.window)
            for origin in train_origins
        ],
        axis=0,
    )
    preprocessor = ConditionPreprocessor(profile.window).fit(raw_train_conditions)
    gpu_index = GPU_ORDER.index(profile.name)
    train_anchors = series.target[train_origins, gpu_index]
    train_targets = series.target[
        train_origins[:, None] + np.arange(1, HORIZONS + 1)[None, :],
        gpu_index,
    ]
    train_residuals = train_targets - train_anchors[:, None]
    codec = construct_ddah(train_residuals)

    train = build_origin_bundle(
        series, profile, train_origins, preprocessor, codec=codec
    )
    validation = build_origin_bundle(
        series, profile, validation_origins, preprocessor, codec=codec
    )
    test = build_origin_bundle(series, profile, test_origins, preprocessor, codec=codec)
    return PreparedSyntheticData(
        series=series,
        profile=profile,
        codec=codec,
        preprocessor=preprocessor,
        train=train,
        validation=validation,
        test=test,
    )
