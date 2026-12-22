"""Data assembly, time partitions, and Condition-R1 condition features.

Frozen data-processing conventions:

* The raw event table is aggregated hourly into demand curves ``Y`` for the six
  GPU streams;
* Each training/forecast origin uses its current hour and the preceding ``W``
  hours of history;
* The condition vector is ``[submitted_gcu(W×6), submitted_count(W×6),
  target_demand(W×6), active_gcu(6), calendar(5)]`` with dimension ``18W+11``;
* ``anchor`` is the target GPU's historical demand in the origin hour
  ``Y[h, gpu]``; the forecast target is ``Y[h+1:h+4]`` and the residual is
  ``target - anchor``;
* Partitions are strictly temporal; the Fit range must never be treated as
  out-of-sample evaluation.

This module does not bundle raw data. Users must prepare lawfully obtained data
as NumPy/NPZ following ``data/README.md``; the frozen research results are
registered read-only with the software.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .encoding import DDAHCodec, HORIZONS, codes_to_gray_bits, integers_to_bits

GPU_ORDER = ("A10-P01", "A100-P00", "A800-P00", "GPU1-P00", "GPU2-P01", "H800-P00")
GPU_LABEL = {
    "A10-P01": "A10",
    "A100-P00": "A100",
    "A800-P00": "A800",
    "GPU1-P00": "GPU1",
    "GPU2-P01": "GPU2",
    "H800-P00": "H800",
}
G = len(GPU_ORDER)

# Frozen time partitions (an origin is the current-hour index; targets are
# origin+1..origin+4). Partitions are strictly temporal and non-overlapping:
# TRAIN ends before DEV, QAC_FIT is separated from ASSESSMENT by a 4-hour
# embargo, and Historical Test is separated from Assessment by a 4-hour gap.
# Fit origins are in-sample engineering diagnostics only; Validation and
# Historical Test are exposed frozen ranges, not new unseen test sets.
TRAIN_ORIGINS = tuple(range(47, 3087))
DEV_ORIGINS = tuple(range(3091, 3749))
VALIDATION_ORIGINS = DEV_ORIGINS
REUSED_PRIMARY_ORIGINS = tuple(range(3549, 3749))
QAC_FIT_ORIGINS = tuple(range(3091, 3418))
QAC_EMBARGO_ORIGINS = tuple(range(3418, 3422))
ASSESSMENT_ORIGINS = tuple(range(3422, 3749))
TEST_ORIGINS = tuple(range(3753, 4413))
PARTITIONS = {
    "TRAIN": TRAIN_ORIGINS,
    "FULL_VALIDATION_658": VALIDATION_ORIGINS,
    "REUSED_PRIMARY_200": REUSED_PRIMARY_ORIGINS,
    "QAC_FIT_327": QAC_FIT_ORIGINS,
    "QAC_EMBARGO_4": QAC_EMBARGO_ORIGINS,
    "ASSESSMENT_327": ASSESSMENT_ORIGINS,
    "HISTORICAL_TEST_660": TEST_ORIGINS,
}
PARTITION_LABEL = {
    "FULL_VALIDATION_658": "FULL_VALIDATION_658_EXPOSED_DEV_REFERENCE",
    "REUSED_PRIMARY_200": "C5DD_PRIMARY_RESERVED_200_REUSED",
    "QAC_FIT_327": "QAC_FIT_IN_SAMPLE_ENGINEERING_DIAGNOSTIC_ONLY",
    "QAC_EMBARGO_4": "QAC_FIT_ASSESSMENT_EMBARGO_4",
    "ASSESSMENT_327": "ASSESSMENT_327_QAC_OUT_OF_SAMPLE",
    "HISTORICAL_TEST_660": "HISTORICAL_TEST_660_EXPOSED_AND_FROZEN",
}
HISTORICAL_EXPOSURE = (
    "Validation-658 and Historical-Test-660 are frozen ranges already exposed "
    "in historical research; they do not constitute new unseen test sets and "
    "must not be used to claim new independent generalization."
)


class DataError(RuntimeError):
    """Data shape, partition, or condition-feature error."""


def build_condition(
    h: int,
    target: np.ndarray,
    submitted_gcu: np.ndarray,
    submitted_count: np.ndarray,
    active_gcu: np.ndarray,
    calendar: np.ndarray,
    W: int,
) -> np.ndarray:
    """Build the raw Condition-R1 vector for a single origin.

    All inputs are hour-aligned arrays: ``target``/``submitted_*``/``active_gcu``
    have shape ``[N,6]`` and ``calendar`` has shape ``[N,5]``. Returns a vector
    of length ``18W+11``.
    """
    y = np.asarray(target, dtype=np.float64)
    sg = np.asarray(submitted_gcu, dtype=np.float64)
    sc = np.asarray(submitted_count, dtype=np.float64)
    ac = np.asarray(active_gcu, dtype=np.float64)
    cal = np.asarray(calendar, dtype=np.float64)
    arrays = (("target", y), ("submitted_gcu", sg), ("submitted_count", sc),
              ("active_gcu", ac))
    for name, arr in arrays:
        if arr.ndim != 2 or arr.shape[1] != G:
            raise DataError(f"{name} shape must be [N,{G}]")
    if cal.ndim != 2 or cal.shape[1] != 5:
        raise DataError("calendar shape must be [N,5]")
    lengths = {arr.shape[0] for _, arr in arrays} | {cal.shape[0]}
    if len(lengths) != 1:
        raise DataError("all hourly input arrays must have the same number of rows")
    if any(not np.all(np.isfinite(arr)) for _, arr in arrays) or not np.all(np.isfinite(cal)):
        raise DataError("condition inputs contain non-finite values")
    start = int(h) - int(W) + 1
    if start < 0 or int(h) >= y.shape[0]:
        raise DataError("Origin is outside the data range or lacks sufficient history window")
    return np.concatenate(
        [sg[start:h + 1, :].ravel(), sc[start:h + 1, :].ravel(),
         y[start:h + 1, :].ravel(), ac[h, :], cal[h, :]]
    )


@dataclass
class ConditionPreprocessor:
    """Condition-R1 standardizer; parameters are fitted on Train only."""

    W: int
    window_means: np.ndarray | None = None
    window_stds: np.ndarray | None = None
    count_means: np.ndarray | None = None
    count_stds: np.ndarray | None = None
    active_means: np.ndarray | None = None
    active_stds: np.ndarray | None = None
    target_means: np.ndarray | None = None
    target_stds: np.ndarray | None = None

    @property
    def bw(self) -> int:
        return int(self.W) * G

    @property
    def condition_dim(self) -> int:
        return 18 * int(self.W) + 11

    @staticmethod
    def _std(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = np.asarray(d, dtype=np.float64).mean(axis=0)
        s = np.asarray(d, dtype=np.float64).std(axis=0)
        return m, np.where(s < 1e-6, 1.0, s)

    def fit(self, conditions: np.ndarray) -> "ConditionPreprocessor":
        c = np.asarray(conditions, dtype=np.float64)
        if c.ndim != 2 or c.shape[1] != self.condition_dim:
            raise DataError(f"conditions shape must be [N,{self.condition_dim}]")
        bw = self.bw
        self.window_means, self.window_stds = self._std(np.log1p(np.maximum(c[:, :bw], 0.0)))
        self.count_means, self.count_stds = self._std(c[:, bw:2 * bw])
        self.target_means, self.target_stds = self._std(np.log1p(np.maximum(c[:, 2 * bw:3 * bw], 0.0)))
        self.active_means, self.active_stds = self._std(np.log1p(np.maximum(c[:, 3 * bw:3 * bw + G], 0.0)))
        return self

    def transform(self, condition: np.ndarray) -> np.ndarray:
        """Standardize a single condition vector; the final 5 calendar features are unchanged."""
        if self.window_means is None:
            raise DataError("ConditionPreprocessor has not been fitted")
        c = np.asarray(condition, dtype=np.float64)
        if c.ndim != 1 or c.size != self.condition_dim:
            raise DataError(f"condition must be a vector of length {self.condition_dim}")
        bw = self.bw
        res = np.zeros(self.condition_dim, dtype=np.float64)
        res[:bw] = (np.log1p(np.maximum(c[:bw], 0.0)) - self.window_means) / self.window_stds
        res[bw:2 * bw] = (c[bw:2 * bw] - self.count_means) / self.count_stds
        res[2 * bw:3 * bw] = (np.log1p(np.maximum(c[2 * bw:3 * bw], 0.0)) - self.target_means) / self.target_stds
        res[3 * bw:3 * bw + G] = (np.log1p(np.maximum(c[3 * bw:3 * bw + G], 0.0)) - self.active_means) / self.active_stds
        res[-5:] = c[-5:]
        return res

    def save(self, path) -> None:
        p = Path(path)
        payload = {
            "W": int(self.W),
            "condition_dim": int(self.condition_dim),
            "window_means": self.window_means,
            "window_stds": self.window_stds,
            "count_means": self.count_means,
            "count_stds": self.count_stds,
            "active_means": self.active_means,
            "active_stds": self.active_stds,
            "target_means": self.target_means,
            "target_stds": self.target_stds,
        }
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **payload)

    @classmethod
    def load(cls, path) -> "ConditionPreprocessor":
        with np.load(path, allow_pickle=False) as z:
            return cls(
                W=int(z["W"]),
                window_means=z["window_means"],
                window_stds=z["window_stds"],
                count_means=z["count_means"],
                count_stds=z["count_stds"],
                active_means=z["active_means"],
                active_stds=z["active_stds"],
                target_means=z["target_means"],
                target_stds=z["target_stds"],
            )


@dataclass
class OriginBundle:
    """Read-only origin dataset for one GPU and partition."""

    gpu: str
    origins: np.ndarray
    conditions: np.ndarray
    targets: np.ndarray
    anchors: np.ndarray
    bits: np.ndarray | None = None
    centre_values: np.ndarray | None = None
    identity: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.origins = np.asarray(self.origins, dtype=np.int64)
        self.conditions = np.asarray(self.conditions, dtype=np.float64)
        self.targets = np.asarray(self.targets, dtype=np.float64)
        self.anchors = np.asarray(self.anchors, dtype=np.float64).reshape(-1)
        n = self.origins.size
        if self.conditions.shape[0] != n or self.targets.shape != (n, HORIZONS):
            raise DataError("OriginBundle origins/conditions/targets shapes are inconsistent")
        if self.anchors.size != n:
            raise DataError("OriginBundle anchors count is inconsistent")
        if self.bits is not None:
            self.bits = np.asarray(self.bits, dtype=np.float32)
            if self.bits.shape != (n, HORIZONS * 7):
                raise DataError("bits shape must be [N,28]")
        if self.centre_values is not None:
            self.centre_values = np.asarray(self.centre_values, dtype=np.float64)
            if self.centre_values.shape != (n, HORIZONS):
                raise DataError("centre_values shape must be [N,4]")

    @property
    def residuals(self) -> np.ndarray:
        return self.targets - self.anchors[:, None]


def build_origin_bundle(
    gpu: str,
    origins: np.ndarray,
    conditions: np.ndarray,
    target_curve: np.ndarray,
    *,
    codec=None,
) -> OriginBundle:
    """Assemble an OriginBundle from a target curve and preprocessed conditions."""
    if gpu not in GPU_LABEL:
        raise DataError(f"Unknown GPU {gpu}")
    g = GPU_ORDER.index(gpu)
    o = np.asarray(origins, dtype=np.int64)
    y = np.asarray(target_curve, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != G:
        raise DataError(f"target_curve shape must be [N,{G}]")
    if np.any(o < 0) or np.any(o + HORIZONS >= y.shape[0]):
        raise DataError("Origin target window exceeds the target curve range")
    targets = y[o[:, None] + np.arange(1, HORIZONS + 1)[None, :], g]
    anchors = y[o, g]
    bits = None
    centre_values = None
    if codec is not None:
        enc = codec.encode_residuals(targets - anchors[:, None])
        bits = enc["bits"]
        centre_values = enc["reconstructed"]
    return OriginBundle(
        gpu=gpu,
        origins=o,
        conditions=np.asarray(conditions, dtype=np.float64),
        targets=targets,
        anchors=anchors,
        bits=bits,
        centre_values=centre_values,
        identity={"gpu": gpu, "n_origins": int(o.size), "condition_dim": int(conditions.shape[1])},
    )


# ---------------------------------------------------------------------------
# Frozen research data entry
#
# Differences from the generic ``build_origin_bundle``: this frozen entry
# reproduces the research-side ``assemble/raw.py`` string/precision semantics
# exactly:
#
# * Condition vectors are first built in float64, the ConditionPreprocessor is
#   fitted on the frozen Train origins, and each row is then transformed and
#   cast to float32;
# * The mathematical definition of the demand anchor is the raw demand series
#   value ``Y[origin, gpu]``. Validation/Fit/Assessment and Historical Test all
#   use that raw value. Recovering Validation anchors by inverting the float32
#   standardized condition introduces floating-point offsets on the order of
#   ~1e-5 to 1e-4, misaligning prediction atoms and labels that should
#   coincide and collapsing all QAC PIT jumps to zero;
# * The historical frozen Train path still retains last-frame float32
#   standardized inverse-transform semantics so that the frozen Train code
#   bitstrings, checkpoints, and historical reproduction records remain
#   byte-identical (Train is not retrained here); any new evaluation comparing
#   Train/Validation/Test uses raw ``Y[origin, gpu]`` as the sole anchor
#   definition;
# * DDA-H residual encoding matches the codec frozen with the package (GPU1
#   uses the ``train_bits`` compatibility key).
# ---------------------------------------------------------------------------
FROZEN_RESEARCH_ENTRY = "GPU_FORECASTING_FROZEN_RESEARCH_DATA_ENTRY_V1"
FROZEN_GPU_WINDOW = {
    "A10-P01": 24, "A100-P00": 12, "A800-P00": 12,
    "GPU1-P00": 12, "GPU2-P01": 24, "H800-P00": 12,
}
FROZEN_CONDITION_DIM = {
    gpu: 18 * int(window) + 11 for gpu, window in FROZEN_GPU_WINDOW.items()
}
FROZEN_SPLIT_ORIGINS = {
    "train": TRAIN_ORIGINS,
    "validation": VALIDATION_ORIGINS,
    "dev": VALIDATION_ORIGINS,
    "test": TEST_ORIGINS,
}
FROZEN_ANCHOR_RULE = {
    # The Train anchor rule is retained only for byte-identical replay of
    # historical codecs/checkpoints; Validation/Fit/Assessment/Test all use
    # the raw ``Y[origin, gpu]`` anchor.
    "train": "LAST_FRAME_FLOAT32_STD_DEMAND_INVERSE",
    "validation": "ORIGINAL_TARGET_DEMAND",
    "dev": "ORIGINAL_TARGET_DEMAND",
    "test": "ORIGINAL_TARGET_DEMAND",
}


def _frozen_canonical_split(split: str) -> str:
    key = str(split).lower()
    if key not in FROZEN_SPLIT_ORIGINS:
        raise DataError(
            f"Unknown frozen split {split!r}; expected train/validation/dev/test"
        )
    return "validation" if key == "dev" else key


def frozen_window(gpu: str) -> int:
    if gpu not in FROZEN_GPU_WINDOW:
        raise DataError(f"Unknown GPU {gpu}")
    return int(FROZEN_GPU_WINDOW[gpu])


def frozen_condition_dim(gpu: str) -> int:
    return int(FROZEN_CONDITION_DIM[gpu])


def frozen_codec_path(gpu: str, root=None) -> Path:
    """Locate the frozen codec; ``root`` points to the delivery root (containing assets/).

    When ``root`` is omitted, the package asset lookup order is used: the
    ``GPU_FORECASTING_ASSETS`` environment variable, ``assets/`` in the current
    directory, and ``assets/`` under the source/delivery root. The installed
    wheel does not embed ``assets/``; customers must set the environment
    variable or run from the delivery directory.
    """
    if gpu not in GPU_LABEL:
        raise DataError(f"Unknown GPU {gpu}")
    if root is not None:
        base = Path(root)
    else:
        from .config import assets_root

        base = assets_root()
    path = base / "codecs" / GPU_LABEL[gpu] / "DDA_H_V1.npz"
    if not path.is_file():
        raise DataError(f"Frozen DDA-H codec does not exist: {path}")
    return path


def load_frozen_codec(gpu: str, root=None) -> DDAHCodec:
    """Load the bundled licensed codec; does not read research source code or raw data."""
    return DDAHCodec.load_npz(frozen_codec_path(gpu, root))


def _frozen_hourly_arrays(
    target_curve, submitted_gcu, submitted_count, active_gcu, calendar,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(target_curve, dtype=np.float64)
    sg = np.asarray(submitted_gcu, dtype=np.float64)
    sc = np.asarray(submitted_count, dtype=np.float64)
    ac = np.asarray(active_gcu, dtype=np.float64)
    cal = np.asarray(calendar, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != G:
        raise DataError(f"target_curve shape must be [N,{G}]")
    for name, arr in (("submitted_gcu", sg), ("submitted_count", sc),
                      ("active_gcu", ac)):
        if arr.shape != y.shape:
            raise DataError(f"{name} shape must match target_curve; got {arr.shape}")
    if cal.ndim != 2 or cal.shape[1] != 5 or cal.shape[0] != y.shape[0]:
        raise DataError("calendar shape must be [N,5] with the same length as target_curve")
    for name, arr in (("target_curve", y), ("submitted_gcu", sg),
                      ("submitted_count", sc), ("active_gcu", ac),
                      ("calendar", cal)):
        if not np.all(np.isfinite(arr)):
            raise DataError(f"{name} contains non-finite values")
    return y, sg, sc, ac, cal


def _frozen_raw_conditions(
    gpu: str,
    origins,
    *,
    target_curve,
    submitted_gcu,
    submitted_count,
    active_gcu,
    calendar,
) -> np.ndarray:
    y, sg, sc, ac, cal = _frozen_hourly_arrays(
        target_curve, submitted_gcu, submitted_count, active_gcu, calendar,
    )
    w = frozen_window(gpu)
    o = np.asarray(origins, dtype=np.int64)
    if o.ndim != 1 or o.size == 0:
        raise DataError("origins must be a non-empty 1-D array")
    if int(o.min()) < w - 1 or int(o.max()) + HORIZONS >= y.shape[0]:
        raise DataError("Frozen origin is outside the data range or lacks sufficient history window")
    return np.stack(
        [build_condition(int(h), y, sg, sc, ac, cal, w) for h in o],
        axis=0,
    )


def fit_frozen_condition_preprocessor(
    gpu: str,
    *,
    target_curve,
    submitted_gcu,
    submitted_count,
    active_gcu,
    calendar,
    origins=None,
) -> ConditionPreprocessor:
    """Fit the standardizer on the frozen Train origins.

    The frozen entry permits fitting only on the complete ``TRAIN_ORIGINS``;
    other partitions must reuse this Train standardizer and must not refit on
    Validation/Test.
    """
    if gpu not in FROZEN_GPU_WINDOW:
        raise DataError(f"Unknown GPU {gpu}")
    o = TRAIN_ORIGINS if origins is None else np.asarray(origins, dtype=np.int64)
    if tuple(int(x) for x in np.asarray(o).ravel()) != TRAIN_ORIGINS:
        raise DataError("Frozen standardizer can only be fitted on the complete TRAIN_ORIGINS")
    raw = _frozen_raw_conditions(
        gpu, o, target_curve=target_curve, submitted_gcu=submitted_gcu,
        submitted_count=submitted_count, active_gcu=active_gcu,
        calendar=calendar,
    )
    prep = ConditionPreprocessor(frozen_window(gpu)).fit(raw)
    if prep.condition_dim != frozen_condition_dim(gpu):
        raise DataError("Frozen condition dimension does not match the protocol")
    return prep


def build_frozen_conditions(
    gpu: str,
    split: str,
    *,
    target_curve,
    submitted_gcu,
    submitted_count,
    active_gcu,
    calendar,
    preprocessor: ConditionPreprocessor | None = None,
    origins=None,
) -> tuple[np.ndarray, ConditionPreprocessor]:
    """Build the frozen float32 condition field; returns ``(conditions, preprocessor)``."""
    canonical = _frozen_canonical_split(split)
    o = np.asarray(
        FROZEN_SPLIT_ORIGINS[canonical] if origins is None else origins,
        dtype=np.int64,
    )
    raw = _frozen_raw_conditions(
        gpu, o, target_curve=target_curve, submitted_gcu=submitted_gcu,
        submitted_count=submitted_count, active_gcu=active_gcu,
        calendar=calendar,
    )
    w = frozen_window(gpu)
    if preprocessor is None:
        if canonical != "train":
            raise DataError(
                "Non-Train partitions must reuse the frozen Train standardizer; refitting is forbidden"
            )
        prep = ConditionPreprocessor(w).fit(raw)
    else:
        prep = preprocessor
        if int(prep.W) != w:
            raise DataError(
                f"Standardizer window {prep.W} does not match the frozen window {w} for {gpu}"
            )
        if prep.condition_dim != frozen_condition_dim(gpu):
            raise DataError("Frozen condition dimension does not match the protocol")
        required = (
            "window_means", "window_stds", "count_means", "count_stds",
            "active_means", "active_stds", "target_means", "target_stds",
        )
        missing = [name for name in required if getattr(prep, name) is None]
        if missing:
            raise DataError(f"Standardizer has not been fitted; missing {missing}")
    conditions = np.stack([prep.transform(row) for row in raw], axis=0).astype(
        np.float32
    )
    if conditions.shape != (len(o), frozen_condition_dim(gpu)):
        raise DataError("Frozen condition field shape does not match the protocol")
    return conditions, prep


def build_frozen_anchors(
    gpu: str,
    split: str,
    origins,
    target_curve,
    conditions,
    preprocessor: ConditionPreprocessor,
) -> np.ndarray:
    """Compute anchors under the unified anchor semantics.

    Validation/Fit/Assessment/Test always use the raw demand series value
    ``Y[origin, gpu]``, matching the mathematical definition and label
    construction path. Only Train retains the historical frozen float32
    standardized last-frame inverse-transform path, used to reproduce the
    frozen codebook/checkpoints (no retraining).
    """
    canonical = _frozen_canonical_split(split)
    if gpu not in FROZEN_GPU_WINDOW:
        raise DataError(f"Unknown GPU {gpu}")
    y = np.asarray(target_curve, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != G:
        raise DataError(f"target_curve shape must be [N,{G}]")
    o = np.asarray(origins, dtype=np.int64)
    if o.size and (int(o.min()) < 0 or int(o.max()) >= y.shape[0]):
        raise DataError("frozen anchor Origin is outside the target curve")
    if canonical != "train":
        anchors = y[o, GPU_ORDER.index(gpu)]
        if not np.all(np.isfinite(anchors)):
            raise DataError("raw evaluation anchors contain non-finite values")
        return anchors
    c = np.asarray(conditions, dtype=np.float32)
    if c.ndim != 2 or c.shape[0] != o.size:
        raise DataError("conditions and origins counts do not match")
    if c.shape[1] != frozen_condition_dim(gpu):
        raise DataError("Frozen condition field dimension does not match the protocol")
    if preprocessor is None or preprocessor.target_means is None:
        raise DataError("Frozen Train anchor requires a fitted standardizer")
    w = frozen_window(gpu)
    pos = 6 * w - 6 + GPU_ORDER.index(gpu)
    if pos < 0 or pos >= 6 * w:
        raise DataError("Frozen anchor target feature position is out of range")
    idx = 12 * w + pos
    z = (
        c[:, idx].astype(np.float64) * np.asarray(preprocessor.target_stds)[pos]
        + np.asarray(preprocessor.target_means)[pos]
    )
    anchors = np.maximum(0.0, np.expm1(z))
    if not np.all(np.isfinite(anchors)):
        raise DataError("Frozen anchor contains non-finite values")
    return anchors


def build_frozen_origin_bundle(
    gpu: str,
    split: str,
    *,
    target_curve,
    submitted_gcu,
    submitted_count,
    active_gcu,
    calendar,
    codec: DDAHCodec | None = None,
    preprocessor: ConditionPreprocessor | None = None,
    origins=None,
    verify_train_bits: bool = True,
) -> OriginBundle:
    """Frozen research entry: construct an OriginBundle matching the research side field by field.

    By default this uses the complete frozen partitions (Train 3040 / Validation
    658 / Test 660); float32 conditions, anchor rules, and DDA-H bits follow the
    frozen authoritative reproduction.
    """
    canonical = _frozen_canonical_split(split)
    if gpu not in FROZEN_GPU_WINDOW:
        raise DataError(f"Unknown GPU {gpu}")
    o = np.asarray(
        FROZEN_SPLIT_ORIGINS[canonical] if origins is None else origins,
        dtype=np.int64,
    )
    if codec is None:
        codec = load_frozen_codec(gpu)
    conditions, prep = build_frozen_conditions(
        gpu, canonical, target_curve=target_curve,
        submitted_gcu=submitted_gcu, submitted_count=submitted_count,
        active_gcu=active_gcu, calendar=calendar,
        preprocessor=preprocessor, origins=o,
    )
    anchors = build_frozen_anchors(
        gpu, canonical, o, target_curve, conditions, prep,
    )
    y = np.asarray(target_curve, dtype=np.float64)
    g = GPU_ORDER.index(gpu)
    targets = y[o[:, None] + np.arange(1, HORIZONS + 1)[None, :], g]
    if targets.shape != (o.size, HORIZONS):
        raise DataError("Frozen targets shape is inconsistent")
    bits_info = None
    if verify_train_bits and canonical == "train":
        bits_info = _verify_frozen_train_bits(
            gpu, o, targets - anchors[:, None], codec,
        )
    enc = codec.encode_residuals(targets - anchors[:, None])
    bits = np.asarray(enc["bits"], dtype=np.float32)
    if bits.shape != (o.size, HORIZONS * 7):
        raise DataError("Frozen DDA-H bits shape is inconsistent")
    return OriginBundle(
        gpu=gpu,
        origins=o,
        conditions=conditions,
        targets=targets,
        anchors=anchors,
        bits=bits,
        centre_values=enc["reconstructed"],
        identity={
            "schema": FROZEN_RESEARCH_ENTRY,
            "gpu": gpu,
            "split": canonical,
            "n_origins": int(o.size),
            "window": int(frozen_window(gpu)),
            "condition_dim": int(frozen_condition_dim(gpu)),
            "conditions_dtype": "float32",
            "anchor_rule": FROZEN_ANCHOR_RULE[canonical],
            "codec_centres_sha256": codec.identity()["centres_sha256"],
            "train_bits_verified": bool(bits_info and bits_info.get("verified")),
            "train_bits_key": (bits_info or {}).get("key"),
            "train_bits_semantics": (bits_info or {}).get("semantics"),
        },
    )


def _verify_frozen_train_bits(
    gpu: str, origins, residuals: np.ndarray, codec: DDAHCodec,
) -> dict:
    """Verify the frozen Train codebook, physical codes, and Gray bit ordering.

    The authoritative GPU1 NPZ ``train_bits`` actually stores the binary
    expansion of physical codes (BINARY); the Gray bits required for training
    must be remapped from ``train_codes``, and the two must not be mixed. For
    the other GPUs, ``train_gray_bits`` stores Gray bits directly.
    """
    path = frozen_codec_path(gpu)
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if "train_gray_bits" in keys:
            key = "train_gray_bits"
            raw_bits = np.asarray(z[key], dtype=np.float32)
            semantics = "GRAY"
        elif "train_bits" in keys:
            key = "train_bits"
            raw_bits = np.asarray(z[key], dtype=np.float32)
            semantics = "UNDETERMINED"
        elif "train_gray_integers" in keys:
            key = "train_gray_integers"
            raw_bits = None
            semantics = "GRAY_INTEGER"
        else:
            raise DataError(
                f"{gpu} frozen codec is missing train_gray_bits/train_bits/"
                "train_gray_integers"
            )
        if "train_codes" not in keys or "train_origins" not in keys:
            raise DataError(f"{gpu} frozen codec is missing train_codes/train_origins")
        frozen_codes = np.asarray(z["train_codes"], dtype=np.int64)
        frozen_origins = np.asarray(z["train_origins"], dtype=np.int64)
        if key == "train_gray_integers":
            frozen_gray_integers = np.asarray(z[key], dtype=np.int64)
    o = np.asarray(origins, dtype=np.int64)
    if not np.array_equal(o, frozen_origins):
        raise DataError(f"{gpu} frozen Train origins do not match codec registration")
    if frozen_codes.shape != (o.size, HORIZONS):
        raise DataError(f"{gpu} frozen Train codes have an unexpected shape")
    enc = codec.encode_residuals(residuals)
    if not np.array_equal(enc["codes"], frozen_codes):
        raise DataError(
            f"{gpu} frozen Train physical codes do not match reconstructed DDA-H encoding; "
            "Train anchor/condition reproduction failed"
        )
    expected_bits = codes_to_gray_bits(enc["codes"]).astype(np.float32)
    if key == "train_gray_integers":
        gray_integers = _physical_gray_integers(enc["codes"])
        if not np.array_equal(gray_integers, frozen_gray_integers):
            raise DataError(f"{gpu} frozen Train Gray integers do not match the reconstructed encoding")
        raw_bits = integers_to_bits(frozen_gray_integers).reshape(
            o.size, HORIZONS * 7
        )
    if raw_bits.shape != (o.size, HORIZONS * 7):
        raise DataError(f"{gpu} frozen Train bits have an unexpected shape: {raw_bits.shape}")
    if not np.all(np.isin(raw_bits, [0.0, 1.0])):
        raise DataError(f"{gpu} frozen Train bits are not binary")
    if key == "train_bits":
        gray_bits = expected_bits
        binary_bits = integers_to_bits(frozen_codes).reshape(o.size, HORIZONS * 7)
        if np.array_equal(raw_bits, gray_bits):
            semantics = "GRAY"
        elif np.array_equal(raw_bits, binary_bits):
            # Actual layout of the authoritative GPU1 asset; training still uses
            # Gray bits remapped from physical codes.
            semantics = "BINARY"
        else:
            raise DataError(
                f"{gpu} frozen Train bits are neither Gray nor physical-code BINARY; "
                "bit ordering cannot be interpreted"
            )
    elif key == "train_gray_bits" and not np.array_equal(raw_bits, expected_bits):
        raise DataError(f"{gpu} frozen Train Gray bits do not match the reconstructed encoding")
    return {
        "verified": True,
        "key": key,
        "semantics": semantics,
        "frozen_codes_sha256": _array_sha256(frozen_codes),
        "gray_bits_sha256": _array_sha256(expected_bits),
    }


def frozen_train_bits_semantics(gpu: str, root=None) -> dict:
    """Report the actual semantics of the bundled codebook Train bits so BINARY is not mistaken for Gray.

    Returns ``{"key": ..., "semantics": "GRAY"|"GRAY_INTEGER"|"BINARY"}``.
    The authoritative GPU1 package stores ``train_bits`` + ``train_codes``,
    which are actually the BINARY expansion of physical codes; the training
    entry automatically remaps them to Gray.
    """
    path = frozen_codec_path(gpu, root)
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        codes = (
            np.asarray(z["train_codes"], dtype=np.int64)
            if "train_codes" in keys else None
        )
        if "train_gray_bits" in keys:
            return {"key": "train_gray_bits", "semantics": "GRAY"}
        if "train_bits" in keys:
            raw = np.asarray(z["train_bits"], dtype=np.float32)
            if codes is None:
                raise DataError(f"{gpu} train_bits is missing train_codes; semantics cannot be determined")
            gray = codes_to_gray_bits(codes)
            binary = integers_to_bits(codes).reshape(codes.shape[0], HORIZONS * 7)
            if raw.shape == gray.shape and np.array_equal(raw, gray):
                return {"key": "train_bits", "semantics": "GRAY"}
            if raw.shape == binary.shape and np.array_equal(raw, binary):
                return {"key": "train_bits", "semantics": "BINARY"}
            raise DataError(f"{gpu} train_bits bit ordering cannot be interpreted")
        if "train_gray_integers" in keys:
            return {"key": "train_gray_integers", "semantics": "GRAY_INTEGER"}
    raise DataError(f"{gpu} frozen codec is missing Train bit definitions")


def _physical_gray_integers(codes: np.ndarray) -> np.ndarray:
    from .encoding import physical_to_gray

    return np.asarray(physical_to_gray(np.asarray(codes, dtype=np.int64)), dtype=np.int64)


def _array_sha256(array: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes(order="C")
    ).hexdigest()


def load_origin_bundle_npz(path, *, gpu: str | None = None) -> OriginBundle:
    """Read a generic OriginBundle from an NPZ file.

    Supported keys: ``origins``, ``conditions``/``conds``, ``targets``/``y``,
    ``anchors``, ``bits``, ``centre_values``. See ``data/README.md`` for the
    file format.
    """
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        origins = z["origins"]
        conditions = z["conditions"] if "conditions" in keys else z["conds"]
        targets = z["targets"] if "targets" in keys else z["y"]
        anchors = z["anchors"]
        bits = z["bits"] if "bits" in keys else None
        centre_values = z["centre_values"] if "centre_values" in keys else None
        gpu_name = str(np.asarray(z["gpu"])) if "gpu" in keys else (gpu or "UNKNOWN")
    return OriginBundle(
        gpu=gpu_name,
        origins=origins,
        conditions=conditions,
        targets=targets,
        anchors=anchors,
        bits=bits,
        centre_values=centre_values,
        identity={"source_path": str(path), "n_origins": int(np.asarray(origins).size)},
    )


def build_calendar_features(timestamps, is_workday: np.ndarray) -> np.ndarray:
    """5 calendar features: hour sin/cos, weekday sin/cos, and workday flag."""
    import pandas as pd

    ts = pd.to_datetime(pd.Series(timestamps))
    wd = np.asarray(is_workday, dtype=np.float64)
    if wd.size != ts.size:
        raise DataError("is_workday length does not match timestamps")
    return np.column_stack(
        [
            np.sin(2 * np.pi * ts.dt.hour.to_numpy() / 24.0),
            np.cos(2 * np.pi * ts.dt.hour.to_numpy() / 24.0),
            np.sin(2 * np.pi * ts.dt.weekday.to_numpy() / 7.0),
            np.cos(2 * np.pi * ts.dt.weekday.to_numpy() / 7.0),
            wd,
        ]
    ).astype(np.float64)


# Raw source labels used by the supplied job CSV for the six canonical GPU
# streams.  These mirror the authoritative device mapping in the frozen
# research pipeline (p2s1.paths.GPU_MODELS) and are kept in one lookup with
# the software's short GPU_LABEL names so raw and canonical names cannot drift.
GPU_RAW_LABEL = {
    "A10-P01": "A10",
    "A100-P00": "A100-SXM4-80GB",
    "A800-P00": "A800-SXM4-80GB",
    "GPU1-P00": "GPU-series-1",
    "GPU2-P01": "GPU-series-2",
    "H800-P00": "H800",
}
GPU_SOURCE_LABEL = {
    label: gpu
    for gpu in GPU_ORDER
    for label in (GPU_LABEL[gpu], GPU_RAW_LABEL[gpu])
}


def build_target_curve(jobs, *, bin_seconds: int = 3600) -> tuple[np.ndarray, int]:
    """Build six GPU demand curves (GCU) from the HP job event table.

    Expected columns: ``job_type``, ``gpu_model``, ``gpu_request``,
    ``worker_num``, ``submit_time`` (seconds), ``duration`` (seconds).
    Returns ``(Y[N,6], N)``.

    Only HP jobs enter the target curves.  ``gpu_model`` on HP rows accepts
    the actual source labels (``A10``, ``A100-SXM4-80GB``, ``A800-SXM4-80GB``,
    ``GPU-series-1``, ``GPU-series-2``, ``H800``) and the canonical short
    labels (``A10``, ``A100``, ``A800``, ``GPU1``, ``GPU2``, ``H800``);
    raw and short aliases may be mixed and are aggregated into the same
    stream.  Unsupported or missing labels raise ``DataError`` rather than
    being silently dropped.  A supported subset of devices is valid (absent
    streams remain zero), and a supported device with zero GCU demand is a
    legitimate zero curve, not a mapping error.
    """
    import pandas as pd

    df = pd.DataFrame(jobs)
    need = {"job_type", "gpu_model", "gpu_request", "worker_num", "submit_time", "duration"}
    if not need.issubset(df.columns):
        raise DataError(f"Job table is missing columns: {sorted(need - set(df.columns))}")
    hp = df[df["job_type"] == "HP"].copy()
    if hp.empty:
        raise DataError("job table contains no HP jobs")
    source_labels = hp["gpu_model"].astype("string").str.strip()
    if source_labels.isna().any() or (source_labels == "").any():
        raise DataError("HP job rows contain a missing gpu_model label")
    unknown_labels = sorted(set(source_labels.tolist()) - set(GPU_SOURCE_LABEL))
    if unknown_labels:
        raise DataError(
            "Unsupported gpu_model label(s) in HP jobs: "
            f"{unknown_labels}; expected one of {sorted(GPU_SOURCE_LABEL)}"
        )
    hp["_canonical_gpu"] = source_labels.map(GPU_SOURCE_LABEL)
    if not np.all(np.isfinite(hp[["submit_time", "duration", "gpu_request", "worker_num"]]
                              .astype(float).to_numpy())):
        raise DataError("job table contains non-finite HP timing or GPU fields")
    if float(bin_seconds) <= 0.0:
        raise DataError("bin_seconds must be positive")
    hp["gcu"] = hp["gpu_request"].astype(float) * hp["worker_num"].astype(float)
    n_hours = int(np.floor(float(hp["submit_time"].max()) / float(bin_seconds)))
    y = np.zeros((n_hours, G), dtype=np.float64)
    for gi, g in enumerate(GPU_ORDER):
        sub = hp[hp["_canonical_gpu"] == g]
        events: dict[float, float] = {}
        for row in sub.itertuples(index=False):
            t0 = float(row.submit_time)
            events[t0] = events.get(t0, 0.0) + float(row.gcu)
            t1 = t0 + float(row.duration)
            events[t1] = events.get(t1, 0.0) - float(row.gcu)
        ordered = sorted(events.items())
        ei, cur = 0, 0.0
        for hr in range(n_hours):
            start, end = hr * bin_seconds, (hr + 1) * bin_seconds
            while ei < len(ordered) and ordered[ei][0] <= start:
                cur += ordered[ei][1]
                ei += 1
            peak, cp, probe = cur, cur, ei
            while probe < len(ordered) and ordered[probe][0] < end:
                cp += ordered[probe][1]
                peak = max(peak, cp)
                probe += 1
            y[hr, gi] = max(peak, cur)
    return y, n_hours


def oracle_support(values: np.ndarray, h: int) -> dict:
    """Describe residual support for a horizon, for encoding audits."""
    r = np.asarray(values, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] != HORIZONS:
        raise DataError("residual shape must be [N,4]")
    h_idx = int(h)
    if h_idx < 0 or h_idx >= HORIZONS:
        raise DataError(f"horizon index must be in 0..{HORIZONS - 1}")
    rh = r[:, h_idx]
    return {
        "horizon": int(h) + 1,
        "min": float(np.min(rh)),
        "max": float(np.max(rh)),
        "mean": float(np.mean(rh)),
        "n": int(rh.size),
    }
