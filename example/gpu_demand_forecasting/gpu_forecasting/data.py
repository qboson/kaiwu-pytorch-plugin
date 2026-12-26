"""Local GPU job loading, Condition-R1 features, and causal splits.

The input is a raw hourly job table (``job_info_df.csv``) and a calendar table
(``china_2024_calendar.csv``). Job fields used here are:

* ``job_type``: only ``"HP"`` (high-priority) rows enter demand features;
* ``gpu_model``: raw model label mapped explicitly to one of six canonical
  streams, with short aliases accepted; unknown or missing labels raise
  :class:`DataError` instead of silently producing a zero stream;
* ``gpu_request`` and ``worker_num``: dimensionless per-worker GPU count and
  worker count; their product is the job's GCU request;
* ``submit_time`` and ``duration``: relative seconds on the trace time axis.

For each GPU stream the loader builds an hourly peak active-GCU demand curve
with carry-in jobs (GCU, shape ``[N, 6]``), submitted GCU per hour (GCU), HP
job count per hour (jobs), end-of-hour active GCU at ``(h+1)*bin_seconds``
(GCU), and five dimensionless calendar features anchored at
``2024-03-01 00:00:00``. Forecast targets are ``Y[origin+1 .. origin+4]`` and
raw anchors are ``Y[origin]``. Raw business files are read only from explicit
local paths; this module never writes raw or derived business data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .config import (
    BIN_SECONDS,
    CALENDAR_FEATURES,
    CALENDAR_ANCHOR,
    DEFAULT_CONFIG,
    GPU_ORDER,
    GPU_PROFILES,
    GPU_SOURCE_LABEL,
    HORIZONS,
    NUM_GPU_STREAMS,
    VISIBLE_DIM,
    Config,
    GPUProfile,
    condition_dim_for_window,
)
from .utils import DDAHCodec, construct_ddah

# Job-table fields read by the loader. ``submit_time`` and ``duration`` are in
# seconds; ``gpu_request`` and ``worker_num`` are non-negative dimensionless
# counts whose product defines GCU demand.
REQUIRED_JOB_COLUMNS = (
    "job_type",
    "gpu_model",
    "gpu_request",
    "worker_num",
    "submit_time",
    "duration",
)
# Calendar fields: one ISO date and a 0/1 workday indicator per day.
REQUIRED_CALENDAR_COLUMNS = ("date", "is_workday")
# Optional node inventory columns; checked for input completeness only.
REQUIRED_NODE_INFO_COLUMNS = (
    "gpu_model",
    "gpu_capacity_num",
    "cpu_num",
    "node_name",
)


class DataError(RuntimeError):
    """Invalid real-data file, shape, condition, origin, or split."""


@dataclass
class HourlyData:
    """Hour-aligned real GPU arrays for the six canonical streams.

    All hourly arrays share row ``h`` (hour index ``h``) and are aligned to
    ``gpu_order`` columns. Units differ by field: GCU for demand/GCU fields,
    job count for ``submitted_count``, and dimensionless values for calendar.

    Attributes:
        target (np.ndarray): Hourly peak active GCU demand with carry-in,
            shape ``[N,6]``, float64, GCU; entry ``[h, g]`` is the peak active
            GCU during hour ``h`` for GPU stream ``g``.
        submitted_gcu (np.ndarray): GCU submitted during hour ``h``, shape
            ``[N,6]``, float64, GCU.
        submitted_count (np.ndarray): Number of submitted HP jobs in hour
            ``h``, shape ``[N,6]``, float64, jobs.
        active_gcu (np.ndarray): Active GCU at the end-of-hour boundary
            ``(h+1)*bin_seconds``, shape ``[N,6]``, float64, GCU.
        calendar (np.ndarray): Five dimensionless features per hour, shape
            ``[N,5]``: sin/cos of hour, sin/cos of weekday, and workday flag.
        bin_seconds (int): Hourly bin width in seconds (default 3,600).
        gpu_order (tuple[str, ...]): Canonical six-stream column order.
        source (dict): Read-only source metadata (paths, row counts, node-info
            validation summary); never contains raw business rows.
    """

    target: np.ndarray
    submitted_gcu: np.ndarray
    submitted_count: np.ndarray
    active_gcu: np.ndarray
    calendar: np.ndarray
    bin_seconds: int = BIN_SECONDS
    gpu_order: Tuple[str, ...] = GPU_ORDER
    source: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Coerce arrays to float64 and validate shapes, finiteness, and signs.

        All arrays are copied to float64. Shapes must match ``[N,6]`` for
        demand/activity arrays and ``[N,5]`` for calendar; demand, submitted,
        and active values must be non-negative and finite.
        """
        self.target = np.asarray(self.target, dtype=np.float64)
        self.submitted_gcu = np.asarray(self.submitted_gcu, dtype=np.float64)
        self.submitted_count = np.asarray(self.submitted_count, dtype=np.float64)
        self.active_gcu = np.asarray(self.active_gcu, dtype=np.float64)
        self.calendar = np.asarray(self.calendar, dtype=np.float64)
        self.bin_seconds = int(self.bin_seconds)
        self.gpu_order = tuple(self.gpu_order)
        if self.bin_seconds < 1:
            raise DataError("bin_seconds must be positive")
        if len(self.gpu_order) != NUM_GPU_STREAMS or self.gpu_order != GPU_ORDER:
            raise DataError("gpu_order must equal the six canonical GPU streams")
        expected = (self.target.shape[0], NUM_GPU_STREAMS)
        if self.target.ndim != 2 or self.target.shape[1] != NUM_GPU_STREAMS:
            raise DataError(f"target shape must be [N,{NUM_GPU_STREAMS}]")
        for name, array in (
            ("submitted_gcu", self.submitted_gcu),
            ("submitted_count", self.submitted_count),
            ("active_gcu", self.active_gcu),
        ):
            if array.shape != expected:
                raise DataError(f"{name} shape must be {expected}, got {array.shape}")
        if self.calendar.shape != (self.target.shape[0], CALENDAR_FEATURES):
            raise DataError(
                f"calendar shape must be [{self.target.shape[0]},{CALENDAR_FEATURES}]"
            )
        for name, array in (
            ("target", self.target),
            ("submitted_gcu", self.submitted_gcu),
            ("submitted_count", self.submitted_count),
            ("active_gcu", self.active_gcu),
            ("calendar", self.calendar),
        ):
            if not np.all(np.isfinite(array)):
                raise DataError(f"{name} contains non-finite values")
        for name, array in (
            ("target", self.target),
            ("submitted_gcu", self.submitted_gcu),
            ("submitted_count", self.submitted_count),
            ("active_gcu", self.active_gcu),
        ):
            if np.any(array < 0.0):
                raise DataError(f"{name} contains negative values")

    @property
    def n_hours(self) -> int:
        """Return the number of hourly rows."""
        return int(self.target.shape[0])


@dataclass
class OriginBundle:
    """Origins, transformed conditions, raw anchors, and targets for one split.

    Row ``i`` describes one forecast origin ``h = origins[i]``: ``anchors[i]``
    is the raw demand at hour ``h``, and ``targets[i, j]`` is the demand at
    hour ``h + 1 + j`` for horizons H1..H4. Residuals are
    ``targets - anchors[:, None]``. Conditions are the standardized
    Condition-R1 vectors; optional bits/centres cache the DDA-H encoding.

    Attributes:
        gpu (str): Canonical GPU stream name.
        origins (np.ndarray): Origin hour indices, shape ``[N]``, int64.
        conditions (np.ndarray): Transformed Condition-R1 vectors, shape
            ``[N,18W+11]``, finite float (normally float32).
        anchors (np.ndarray): Raw origin-hour demands ``Y[origin,gpu]``, shape
            ``[N]``, float64, GCU.
        targets (np.ndarray): Demands at ``origin+1..origin+4``, shape
            ``[N,4]``, float64, GCU.
        split (str | None): Split label such as ``"train"``, ``"validation"``,
            ``"qac_fit"``, ``"assessment"``, or ``"test"``.
        bits (np.ndarray | None): Encoded 28 Gray bits per origin, shape
            ``[N,28]``, float32, when a codec was supplied.
        centre_values (np.ndarray | None): Reconstructed residual centres,
            shape ``[N,4]``, float64, GCU, when a codec was supplied.
        identity (dict): JSON-friendly data-identity metadata.
    """

    gpu: str
    origins: np.ndarray
    conditions: np.ndarray
    anchors: np.ndarray
    targets: np.ndarray
    split: str | None = None
    bits: np.ndarray | None = None
    centre_values: np.ndarray | None = None
    identity: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate origin, condition, anchor, target, bits, and centre arrays.

        Ensures a known GPU stream, at least one origin, matching row counts,
        finite condition/anchor/target values, and expected shapes for optional
        ``bits`` (``[N,28]``) and ``centre_values`` (``[N,4]``).
        """
        if self.gpu not in GPU_PROFILES:
            raise DataError(f"Unknown GPU stream: {self.gpu!r}")
        self.origins = np.asarray(self.origins, dtype=np.int64).reshape(-1)
        self.conditions = np.asarray(self.conditions)
        self.anchors = np.asarray(self.anchors, dtype=np.float64).reshape(-1)
        self.targets = np.asarray(self.targets, dtype=np.float64)
        count = self.origins.size
        if count < 1:
            raise DataError("OriginBundle must contain at least one origin")
        if self.conditions.ndim != 2 or self.conditions.shape[0] != count:
            raise DataError("conditions row count does not match origins")
        if self.conditions.dtype.kind != "f" or not np.all(np.isfinite(self.conditions)):
            raise DataError("conditions must be finite floating-point values")
        if self.anchors.size != count or not np.all(np.isfinite(self.anchors)):
            raise DataError("anchors length does not match origins or is non-finite")
        if self.targets.shape != (count, HORIZONS) or not np.all(np.isfinite(self.targets)):
            raise DataError(f"targets shape must be [{count},{HORIZONS}] and finite")
        if self.bits is not None:
            self.bits = np.asarray(self.bits, dtype=np.float32)
            if self.bits.shape != (count, VISIBLE_DIM):
                raise DataError(f"bits shape must be [{count},{VISIBLE_DIM}]")
            if not np.all(np.isfinite(self.bits)):
                raise DataError("bits contain non-finite values")
        if self.centre_values is not None:
            self.centre_values = np.asarray(self.centre_values, dtype=np.float64)
            if self.centre_values.shape != (count, HORIZONS):
                raise DataError(f"centre_values shape must be [{count},{HORIZONS}]")
            if not np.all(np.isfinite(self.centre_values)):
                raise DataError("centre_values contain non-finite values")

    @property
    def residuals(self) -> np.ndarray:
        """Return ``targets - anchors[:, None]`` with shape ``[N,4]`` in GCU.

        Positive values mean demand above the origin-hour anchor; negative
        values mean demand below it. No clamping is applied here.
        """
        return self.targets - self.anchors[:, None]


@dataclass
class PreparedData:
    """Prepared real-data splits with Train-fitted scaler and codec.

    The scaler and DDA-H codec are fitted once on the complete configured
    Train range; explicit origin limits only subsample the bundles returned
    for bounded runs. Every bundle uses raw ``Y[origin, gpu]`` anchors.

    Attributes:
        series (HourlyData): Complete loaded hourly arrays.
        profile (GPUProfile): Selected GPU profile (window and labels).
        codec (DDAHCodec): Residual codec fitted on complete Train targets and
            raw anchors, shape ``[4,128]`` centres.
        preprocessor (ConditionPreprocessor): Standardizer fitted on complete
            Train raw conditions only.
        train (OriginBundle): Training origins (possibly explicitly limited).
        validation (OriginBundle): Validation range (possibly limited).
        qac_fit (OriginBundle): QAC Fit subset (possibly limited).
        assessment (OriginBundle): QAC Assessment split (possibly limited).
        test (OriginBundle): Historical Test split (possibly limited).
        split_ranges (dict): Inclusive ``(start, end)`` origin ranges from the
            selected configuration.
        identity (dict): Fit/anchor/protocol metadata for reports and logs.
    """

    series: HourlyData
    profile: GPUProfile
    codec: DDAHCodec
    preprocessor: "ConditionPreprocessor"
    train: OriginBundle
    validation: OriginBundle
    qac_fit: OriginBundle
    assessment: OriginBundle
    test: OriginBundle
    split_ranges: dict
    identity: dict = field(default_factory=dict)


def _require_file(path, description: str) -> Path:
    """Resolve and require an existing input file with a descriptive error.

    Args:
        path (str | Path): Candidate local file path; ``~`` is expanded.
        description (str): Human-readable label used in the error message.

    Returns:
        Path: Existing regular file path.

    Raises:
        DataError: If the resolved path does not exist or is not a file.
    """
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise DataError(f"{description} not found: {resolved}")
    return resolved


def _canonical_gpu_label(value) -> str:
    """Map one raw or short GPU label to its canonical stream name.

    Raw labels (for example ``"A100-SXM4-80GB"``) and accepted short aliases
    (for example ``"A100"``) are matched against ``GPU_SOURCE_LABEL``. Missing,
    empty, or unsupported labels raise :class:`DataError` rather than being
    silently dropped or mapped to a zero stream.
    """
    if value is None or pd.isna(value):
        raise DataError("HP job rows contain a missing gpu_model label")
    text = str(value).strip()
    if not text:
        raise DataError("HP job rows contain an empty gpu_model label")
    if text not in GPU_SOURCE_LABEL:
        raise DataError(
            f"Unsupported gpu_model label {text!r}; expected one of "
            f"{sorted(GPU_SOURCE_LABEL)}"
        )
    return GPU_SOURCE_LABEL[text]


def _prepare_hp_jobs(jobs, bin_seconds: int) -> pd.DataFrame:
    """Validate a job table and return normalized HP rows with GCU values.

    Args:
        jobs (pandas.DataFrame | sequence[dict]): Raw job table containing
            ``REQUIRED_JOB_COLUMNS``.
        bin_seconds (int): Positive hourly bin width in seconds.

    Returns:
        pandas.DataFrame: Copy of rows with ``job_type == "HP"``, with
        canonical stream names in ``_gpu`` (column name) and
        ``gcu = gpu_request * worker_num``.

    Raises:
        DataError: If columns are missing, no HP rows remain, a GPU label is
            invalid, numeric fields are non-finite/negative, or conversion
            fails.
    """
    if isinstance(bin_seconds, bool) or not isinstance(bin_seconds, int) or bin_seconds < 1:
        raise DataError("bin_seconds must be a positive integer")
    try:
        df = jobs.copy() if isinstance(jobs, pd.DataFrame) else pd.DataFrame(jobs)
    except Exception as exc:  # noqa: BLE001 - surface a clear input error
        raise DataError(f"Job table cannot be converted to a DataFrame: {exc}") from exc
    missing = [column for column in REQUIRED_JOB_COLUMNS if column not in df.columns]
    if missing:
        raise DataError(f"Job table is missing columns: {missing}")
    job_type = df["job_type"].astype("string")
    hp = df[job_type == "HP"].copy()
    if hp.empty:
        raise DataError("job table contains no HP jobs")
    hp["_gpu"] = hp["gpu_model"].map(_canonical_gpu_label)
    for column in ("gpu_request", "worker_num", "submit_time", "duration"):
        hp[column] = pd.to_numeric(hp[column], errors="coerce").astype(float)
    numeric = hp[["gpu_request", "worker_num", "submit_time", "duration"]].to_numpy()
    if not np.all(np.isfinite(numeric)):
        raise DataError("job table contains non-finite HP timing or GPU fields")
    if float(hp["submit_time"].min()) < 0.0 or float(hp["duration"].min()) < 0.0:
        raise DataError("job table contains negative submit_time or duration")
    if np.any(hp["gpu_request"].to_numpy() < 0.0) or np.any(hp["worker_num"].to_numpy() < 0.0):
        raise DataError("job table contains negative gpu_request or worker_num")
    hp["gcu"] = hp["gpu_request"] * hp["worker_num"]
    return hp


def _build_target_curve_from_hp(hp: pd.DataFrame, bin_seconds: int) -> tuple[np.ndarray, int]:
    """Build hourly peak active GCU curves from prepared HP rows.

    For each GPU stream, job start/end events add/subtract ``gcu`` at
    ``submit_time`` and ``submit_time + duration``. Jobs active at the hour
    start are carried in; the peak over ``[start, end)`` (including carry-in
    and all events strictly before ``end``) is stored in ``Y[hour, g]``.
    The number of complete hourly bins is
    ``floor(max(submit_time) / bin_seconds)``.

    Args:
        hp (pandas.DataFrame): Prepared HP rows with ``_gpu``, ``submit_time``,
            ``duration``, and ``gcu`` columns.
        bin_seconds (int): Hourly bin width in seconds.

    Returns:
        tuple[np.ndarray, int]: Demand curve ``Y`` with shape ``[N,6]`` in GCU
        (float64, column order ``GPU_ORDER``) and the hour count ``N``.

    Raises:
        DataError: If fewer than one complete hourly bin exists.
    """
    n_hours = int(np.floor(float(hp["submit_time"].max()) / float(bin_seconds)))
    if n_hours < 1:
        raise DataError("HP jobs do not cover one complete hourly bin")
    y = np.zeros((n_hours, NUM_GPU_STREAMS), dtype=np.float64)
    for gpu_index, gpu_name in enumerate(GPU_ORDER):
        subset = hp[hp["_gpu"] == gpu_name]
        events: dict[float, float] = {}
        for row in subset.itertuples(index=False):
            t0 = float(row.submit_time)
            gcu = float(row.gcu)
            events[t0] = events.get(t0, 0.0) + gcu
            t1 = t0 + float(row.duration)
            events[t1] = events.get(t1, 0.0) - gcu
        ordered = sorted(events.items())
        event_index = 0
        current = 0.0
        for hour in range(n_hours):
            start, end = hour * bin_seconds, (hour + 1) * bin_seconds
            while event_index < len(ordered) and ordered[event_index][0] <= start:
                current += ordered[event_index][1]
                event_index += 1
            peak, cumulative = current, current
            probe = event_index
            while probe < len(ordered) and ordered[probe][0] < end:
                cumulative += ordered[probe][1]
                peak = max(peak, cumulative)
                probe += 1
            y[hour, gpu_index] = max(peak, current)
    return y, n_hours


def build_target_curve(jobs, *, bin_seconds: int = BIN_SECONDS) -> tuple[np.ndarray, int]:
    """Build six-GPU hourly peak active-GCU demand curves from HP jobs.

    Args:
        jobs (pandas.DataFrame | sequence[dict]): Job table containing
            ``job_type``, ``gpu_model``, ``gpu_request``, ``worker_num``,
            ``submit_time`` (seconds), and ``duration`` (seconds). Only HP rows
            enter the target curves; raw GPU labels (for example
            ``A100-SXM4-80GB``) and accepted short aliases are mapped to the
            six canonical streams.
        bin_seconds (int): Hourly bin width in seconds.

    Returns:
        tuple[np.ndarray, int]: Demand matrix ``Y`` with shape ``[N,6]``,
        float64, GCU (hour rows, canonical GPU columns), and the number of
        complete hourly bins ``N``.

    Raises:
        DataError: If columns are missing, no HP jobs exist, labels are
            unsupported/missing, numeric fields are non-finite/negative, or
            the time axis is empty.
    """
    hp = _prepare_hp_jobs(jobs, bin_seconds)
    return _build_target_curve_from_hp(hp, bin_seconds)


def _build_submitted_curves(
    hp: pd.DataFrame, n_hours: int, bin_seconds: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-hour submitted GCU and submitted HP job-count curves.

    Jobs are assigned to bin ``floor(submit_time / bin_seconds)``; each HP job
    adds its ``gcu`` to ``sg`` and one job to ``sc`` for its GPU stream. Jobs
    outside ``[0, n_hours)`` are ignored.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``sg`` (GCU, shape ``[n_hours,6]``) and
        ``sc`` (job count, shape ``[n_hours,6]``), both float64.
    """
    sg = np.zeros((n_hours, NUM_GPU_STREAMS), dtype=np.float64)
    sc = np.zeros((n_hours, NUM_GPU_STREAMS), dtype=np.float64)
    submit = hp["submit_time"].to_numpy(dtype=np.float64)
    gcu = hp["gcu"].to_numpy(dtype=np.float64)
    submit_bin = np.floor(submit / float(bin_seconds)).astype(np.int64)
    gpu_values = hp["_gpu"].to_numpy()
    for gpu_index, gpu_name in enumerate(GPU_ORDER):
        selected = gpu_values == gpu_name
        valid = selected & (submit_bin >= 0) & (submit_bin < n_hours)
        np.add.at(sg[:, gpu_index], submit_bin[valid], gcu[valid])
        np.add.at(sc[:, gpu_index], submit_bin[valid], 1.0)
    return sg, sc


def _build_active_curve(
    hp: pd.DataFrame, n_hours: int, bin_seconds: int
) -> np.ndarray:
    """Build active-GCU curves sampled at ``(h+1)*bin_seconds`` boundaries.

    Start and end events are combined at identical timestamps and swept in
    sorted order. At boundary ``t = (h+1)*bin_seconds`` the active GCU includes
    all events with timestamp ``<= t`` (``searchsorted(..., side="right")``),
    so a job ending or starting exactly on the boundary is reflected in that
    hour's end-of-hour value.

    Returns:
        np.ndarray: Float64 active GCU with shape ``[n_hours,6]``, column order
        ``GPU_ORDER``.
    """
    active = np.zeros((n_hours, NUM_GPU_STREAMS), dtype=np.float64)
    submit = hp["submit_time"].to_numpy(dtype=np.float64)
    duration = hp["duration"].to_numpy(dtype=np.float64)
    gcu = hp["gcu"].to_numpy(dtype=np.float64)
    gpu_values = hp["_gpu"].to_numpy()
    boundaries = (np.arange(n_hours, dtype=np.float64) + 1.0) * float(bin_seconds)
    for gpu_index, gpu_name in enumerate(GPU_ORDER):
        selected = gpu_values == gpu_name
        t0 = submit[selected]
        t1 = t0 + duration[selected]
        if t0.size == 0:
            continue
        gpu_gcu = gcu[selected]
        times = np.concatenate([t0, t1])
        deltas = np.concatenate([gpu_gcu, -gpu_gcu])
        order = np.argsort(times, kind="stable")
        times = times[order]
        deltas = deltas[order]
        unique, inverse = np.unique(times, return_inverse=True)
        merged = np.bincount(inverse, weights=deltas, minlength=unique.size)
        cumulative = np.concatenate([[0.0], np.cumsum(merged)])
        index = np.searchsorted(unique, boundaries, side="right")
        active[:, gpu_index] = cumulative[index]
    return active


def build_calendar_features(timestamps, is_workday) -> np.ndarray:
    """Build five dimensionless calendar features from timestamps and flags.

    Column order is ``[sin(2*pi*hour/24), cos(2*pi*hour/24),
    sin(2*pi*weekday/7), cos(2*pi*weekday/7), is_workday]``. Hours and
    weekdays are taken from the timestamp in its own timezone/representation;
    timestamps are converted by pandas without timezone shifting.

    Args:
        timestamps (sequence): Timestamp values convertible by pandas.
        is_workday (array-like): Matching workday flags (0/1 or numeric).

    Returns:
        np.ndarray: Float64 array of shape ``[N,5]`` with the five features
        in the order described above.

    Raises:
        DataError: If lengths mismatch or workday values are non-finite.
    """
    ts = pd.to_datetime(pd.Series(timestamps))
    weekday_flag = np.asarray(is_workday, dtype=np.float64)
    if weekday_flag.size != ts.size:
        raise DataError("is_workday length does not match timestamps")
    if not np.all(np.isfinite(weekday_flag)):
        raise DataError("is_workday contains non-finite values")
    return np.column_stack(
        [
            np.sin(2.0 * np.pi * ts.dt.hour.to_numpy() / 24.0),
            np.cos(2.0 * np.pi * ts.dt.hour.to_numpy() / 24.0),
            np.sin(2.0 * np.pi * ts.dt.weekday.to_numpy() / 7.0),
            np.cos(2.0 * np.pi * ts.dt.weekday.to_numpy() / 7.0),
            weekday_flag,
        ]
    ).astype(np.float64)


def _build_calendar_curve(
    calendar_csv,
    n_hours: int,
    *,
    bin_seconds: int = BIN_SECONDS,
    anchor: str = CALENDAR_ANCHOR,
) -> np.ndarray:
    """Read the calendar CSV and build hour-aligned calendar features.

    Hour ``h`` uses timestamp ``anchor + (h + 1) * bin_seconds`` and looks up
    ``is_workday`` by that timestamp's ISO date. The CSV must contain
    ``date`` and ``is_workday`` columns and cover every date reached by the
    hour axis.

    Args:
        calendar_csv (str | Path): Local calendar CSV path.
        n_hours (int): Number of hourly rows to generate.
        bin_seconds (int): Hourly bin width in seconds.
        anchor (str): Reference timestamp string for hour zero.

    Returns:
        np.ndarray: Float64 calendar features with shape ``[n_hours,5]``.

    Raises:
        DataError: If the file is missing/unreadable, columns are missing,
            dates or workday values are invalid, or a referenced date is not
            present in the calendar.
    """
    path = _require_file(calendar_csv, "Calendar CSV")
    try:
        calendar = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"Failed to read calendar CSV {path}: {exc}") from exc
    missing = [column for column in REQUIRED_CALENDAR_COLUMNS if column not in calendar.columns]
    if missing:
        raise DataError(f"Calendar CSV {path} is missing columns: {missing}")
    dates = pd.to_datetime(calendar["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if dates.isna().any():
        raise DataError(f"Calendar CSV {path} contains invalid dates")
    workday = pd.to_numeric(calendar["is_workday"], errors="coerce")
    if workday.isna().any():
        raise DataError(f"Calendar CSV {path} contains invalid is_workday values")
    lookup = dict(zip(dates, workday.astype(float)))
    base = pd.Timestamp(anchor)
    stamps = []
    flags = []
    for hour in range(n_hours):
        stamp = base + pd.Timedelta(seconds=(hour + 1) * int(bin_seconds))
        key = stamp.strftime("%Y-%m-%d")
        if key not in lookup:
            raise DataError(f"Calendar CSV {path} is missing date {key}")
        stamps.append(stamp)
        flags.append(lookup[key])
    return build_calendar_features(stamps, np.asarray(flags, dtype=np.float64))


def validate_node_info(node_info_csv) -> dict:
    """Validate an optional ``node_info_df.csv`` and return a summary.

    The demand curves and Condition-R1 features are computed only from the
    job CSV and calendar CSV. When a node-inventory CSV is explicitly supplied,
    this function validates its columns, non-empty rows, and GPU model labels
    for input completeness; it does not alter targets or features.

    Args:
        node_info_csv (str | Path): Path to ``node_info_df.csv``.

    Returns:
        dict: ``path`` (resolved path string), ``rows`` (integer row count),
        and ``gpu_models`` (sorted list of observed model labels).

    Raises:
        DataError: If the file is missing, malformed, has missing columns,
            is empty, or has missing/unknown GPU model labels.
    """
    path = _require_file(node_info_csv, "Node-info CSV")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"Failed to read node-info CSV {path}: {exc}") from exc
    missing = [column for column in REQUIRED_NODE_INFO_COLUMNS if column not in frame.columns]
    if missing:
        raise DataError(f"Node-info CSV {path} is missing columns: {missing}")
    if frame.empty:
        raise DataError(f"Node-info CSV {path} is empty")
    labels = frame["gpu_model"].astype("string").str.strip()
    if labels.isna().any() or (labels == "").any():
        raise DataError(f"Node-info CSV {path} contains missing gpu_model labels")
    unknown = sorted(set(labels.tolist()) - set(GPU_SOURCE_LABEL))
    if unknown:
        raise DataError(
            f"Unsupported gpu_model label(s) in node-info CSV {path}: {unknown}"
        )
    return {
        "path": str(path),
        "rows": int(frame.shape[0]),
        "gpu_models": sorted(set(labels.tolist())),
    }


def load_hourly_data(
    jobs_csv,
    calendar_csv,
    *,
    node_info_csv=None,
    bin_seconds: int = BIN_SECONDS,
    anchor: str = CALENDAR_ANCHOR,
) -> HourlyData:
    """Load local CSV files and construct all six-GPU hourly arrays.

    Args:
        jobs_csv (str | Path): Path to raw ``job_info_df.csv`` containing the
            required job columns (``submit_time``/``duration`` in seconds).
        calendar_csv (str | Path): Path to ``china_2024_calendar.csv`` with
            ``date`` and ``is_workday`` columns.
        node_info_csv (str | Path | None): Optional path to
            ``node_info_df.csv``; validated if supplied but not used to alter
            target or condition formulas.
        bin_seconds (int): Hourly bin width in seconds (default 3,600).
        anchor (str): Calendar timestamp anchor for hour indexing.

    Returns:
        HourlyData: Hour-aligned target/peak demand (GCU), submitted GCU,
        submitted HP count (jobs), end-of-hour active GCU, and five calendar
        feature arrays for the six canonical GPU streams, plus source metadata.

    Raises:
        DataError: If a required file is missing or malformed, columns or
            labels are unsupported, values are non-finite/negative, or the
            time axis cannot produce at least one complete hourly bin.
    """
    jobs_path = _require_file(jobs_csv, "Raw job CSV")
    calendar_path = _require_file(calendar_csv, "Calendar CSV")
    try:
        header = pd.read_csv(jobs_path, nrows=0)
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"Failed to read raw job CSV {jobs_path}: {exc}") from exc
    missing = [column for column in REQUIRED_JOB_COLUMNS if column not in header.columns]
    if missing:
        raise DataError(f"Raw job CSV {jobs_path} is missing columns: {missing}")
    try:
        jobs = pd.read_csv(jobs_path, usecols=list(REQUIRED_JOB_COLUMNS))
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"Failed to read raw job CSV {jobs_path}: {exc}") from exc
    if jobs.empty:
        raise DataError(f"Raw job CSV {jobs_path} is empty")
    hp = _prepare_hp_jobs(jobs, bin_seconds)
    target, n_hours = _build_target_curve_from_hp(hp, bin_seconds)
    submitted_gcu, submitted_count = _build_submitted_curves(hp, n_hours, bin_seconds)
    active_gcu = _build_active_curve(hp, n_hours, bin_seconds)
    calendar = _build_calendar_curve(
        calendar_path, n_hours, bin_seconds=bin_seconds, anchor=anchor
    )
    node_info_summary = None
    if node_info_csv is not None:
        node_info_summary = validate_node_info(node_info_csv)
    return HourlyData(
        target=target,
        submitted_gcu=submitted_gcu,
        submitted_count=submitted_count,
        active_gcu=active_gcu,
        calendar=calendar,
        bin_seconds=int(bin_seconds),
        gpu_order=GPU_ORDER,
        source={
            "jobs_csv": str(jobs_path),
            "calendar_csv": str(calendar_path),
            "node_info": node_info_summary,
            "n_job_rows": int(jobs.shape[0]),
            "n_hp_jobs": int(hp.shape[0]),
            "n_hours": int(n_hours),
            "bin_seconds": int(bin_seconds),
            "calendar_anchor": str(anchor),
        },
    )


def build_condition(
    hour: int,
    target: np.ndarray,
    submitted_gcu: np.ndarray,
    submitted_count: np.ndarray,
    active_gcu: np.ndarray,
    calendar: np.ndarray,
    window: int,
) -> np.ndarray:
    """Build one raw Condition-R1 vector for a single origin hour.

    The vector concatenates, in order, three hour-major ``W x 6`` window
    blocks flattened in C order (hours ``h-W+1 .. h`` inclusive, six GPU
    streams per hour): submitted GCU, submitted HP job count, and target
    hourly peak active GCU demand. It then appends end-of-hour active GCU for
    the current hour ``h`` (6 values) and the current hour's calendar features
    (5 values). No future hours after ``h`` are read. The resulting dimension
    is ``18*W + 11`` (227 for W=12, 443 for W=24).

    Args:
        hour (int): Origin hour index ``h`` (current hour, inclusive).
        target (np.ndarray): Hourly peak active GCU, shape ``[N,6]``, GCU.
        submitted_gcu (np.ndarray): Hourly submitted GCU, shape ``[N,6]``, GCU.
        submitted_count (np.ndarray): Hourly submitted HP count, shape
            ``[N,6]``, jobs.
        active_gcu (np.ndarray): End-of-hour active GCU, shape ``[N,6]``, GCU.
        calendar (np.ndarray): Calendar features, shape ``[N,5]``,
            dimensionless.
        window (int): Historical window length ``W`` in hours.

    Returns:
        np.ndarray: Float64 raw condition vector of length ``18*W+11``.

    Raises:
        DataError: If shapes, finiteness, window, or origin range are invalid
            (including insufficient history or non-negative hour checks).
    """
    y = np.asarray(target, dtype=np.float64)
    sg = np.asarray(submitted_gcu, dtype=np.float64)
    sc = np.asarray(submitted_count, dtype=np.float64)
    ac = np.asarray(active_gcu, dtype=np.float64)
    cal = np.asarray(calendar, dtype=np.float64)
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise DataError("window must be a positive integer")
    if isinstance(hour, bool) or not isinstance(hour, int) or hour < 0:
        raise DataError("origin hour must be a non-negative integer")
    arrays = (
        ("target", y, NUM_GPU_STREAMS),
        ("submitted_gcu", sg, NUM_GPU_STREAMS),
        ("submitted_count", sc, NUM_GPU_STREAMS),
        ("active_gcu", ac, NUM_GPU_STREAMS),
    )
    lengths = set()
    for name, array, width in arrays:
        if array.ndim != 2 or array.shape[1] != width:
            raise DataError(f"{name} shape must be [N,{width}]")
        lengths.add(array.shape[0])
        if not np.all(np.isfinite(array)):
            raise DataError(f"{name} contains non-finite values")
    if cal.ndim != 2 or cal.shape[1] != CALENDAR_FEATURES:
        raise DataError("calendar shape must be [N,5]")
    lengths.add(cal.shape[0])
    if not np.all(np.isfinite(cal)):
        raise DataError("calendar contains non-finite values")
    if len(lengths) != 1:
        raise DataError("all hourly input arrays must have the same number of rows")
    start = int(hour) - int(window) + 1
    if start < 0 or int(hour) >= y.shape[0]:
        raise DataError("Origin is outside the data range or lacks sufficient history window")
    # Concatenation order defines Condition-R1: three hour-major W*6 history
    # blocks followed by current-hour active GCU (6) and calendar (5).
    return np.concatenate(
        [
            sg[start : hour + 1, :].ravel(),
            sc[start : hour + 1, :].ravel(),
            y[start : hour + 1, :].ravel(),
            ac[hour, :],
            cal[hour, :],
        ]
    ).astype(np.float64)


def build_series_condition(series: HourlyData, hour: int, window: int) -> np.ndarray:
    """Build one raw Condition-R1 vector from an :class:`HourlyData` object.

    Convenience wrapper around :func:`build_condition` selecting the hourly
    arrays and six-stream column order stored in ``series``.
    """
    if not isinstance(series, HourlyData):
        raise DataError("series must be an HourlyData instance")
    return build_condition(
        hour,
        series.target,
        series.submitted_gcu,
        series.submitted_count,
        series.active_gcu,
        series.calendar,
        window,
    )


class ConditionPreprocessor:
    """Condition-R1 feature standardizer fitted on Train origins only.

    The three continuous window blocks are transformed as follows: submitted
    GCU, target demand, and active GCU use ``log1p(max(x, 0))`` before
    standardization; submitted job count is standardized on its raw scale;
    the final five calendar features pass through unchanged. Fitting must use
    Train origins only, and the same fitted moments are applied to every
    split. Per-column standard deviations below ``1e-6`` are replaced by
    ``1.0`` to avoid division by zero.

    Args:
        window (int): Historical condition window ``W`` in hours (positive
            integer); determines ``condition_dim = 18W + 11`` and block width
            ``bw = 6W``.
    """

    def __init__(self, window: int):
        """Initialize an unfitted standardizer for history window ``W``.

        Args:
            window (int): Historical condition window ``W`` in hours.

        Raises:
            DataError: If ``window`` is not a positive integer.
        """
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise DataError("window must be a positive integer")
        self.window = int(window)
        self.condition_dim = condition_dim_for_window(self.window)
        self.window_means: np.ndarray | None = None
        self.window_stds: np.ndarray | None = None
        self.count_means: np.ndarray | None = None
        self.count_stds: np.ndarray | None = None
        self.target_means: np.ndarray | None = None
        self.target_stds: np.ndarray | None = None
        self.active_means: np.ndarray | None = None
        self.active_stds: np.ndarray | None = None

    @property
    def bw(self) -> int:
        """Return the six-stream window width ``W * 6``."""
        return self.window * NUM_GPU_STREAMS

    @staticmethod
    def _mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-column mean and standard deviation with tiny std set to 1."""
        array = np.asarray(values, dtype=np.float64)
        mean = array.mean(axis=0)
        std = array.std(axis=0)
        return mean, np.where(std < 1e-6, 1.0, std)

    def fit(self, conditions: np.ndarray) -> "ConditionPreprocessor":
        """Fit standardization moments from a ``[N,condition_dim]`` matrix.

        Fits four groups of moments on the supplied raw Train conditions only:
        window-block submitted GCU (log1p), submitted count (raw), window-block
        target demand (log1p), and six active-GCU values (log1p). Calendar
        columns need no fitted parameters.

        Args:
            conditions (np.ndarray): Raw Condition-R1 matrix with shape
                ``[N,18W+11]``, finite numeric values.

        Returns:
            ConditionPreprocessor: The fitted instance (returned for chaining).

        Raises:
            DataError: If the matrix is empty, non-finite, or has wrong shape.
        """
        values = np.asarray(conditions, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.condition_dim:
            raise DataError(
                f"conditions shape must be [N,{self.condition_dim}], got {values.shape}"
            )
        if values.shape[0] < 1 or not np.all(np.isfinite(values)):
            raise DataError("training conditions are empty or contain non-finite values")
        # Column layout: [submitted_gcu(W*6), submitted_count(W*6),
        # target_demand(W*6), active_gcu(6), calendar(5)]. Only the first
        # three groups and active GCU have fitted moments; calendar features
        # are passed through by transform().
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
        """Transform one or many raw conditions using Train-fitted moments.

        Applies the same log1p/standardization mapping as :meth:`fit` using
        the fitted Train moments, without refitting. A one-dimensional input
        returns a one-dimensional result; a matrix returns a matrix of the
        same shape.

        Args:
            conditions (np.ndarray): Raw condition vector ``[18W+11]`` or
                matrix ``[N,18W+11]``.

        Returns:
            np.ndarray: Float64 standardized condition(s) with the same shape
            as the input; final five calendar features pass through unchanged.

        Raises:
            DataError: If the preprocessor is unfitted, shapes differ, or
                values are non-finite.
        """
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


def build_origin_bundle(
    gpu: str,
    origins: np.ndarray,
    conditions: np.ndarray,
    target_curve: np.ndarray,
    *,
    codec: DDAHCodec | None = None,
    split: str | None = None,
) -> OriginBundle:
    """Assemble an OriginBundle using raw ``Y[origin,gpu]`` anchors.

    For each origin ``h`` in ``origins``, the anchor is the raw demand at
    hour ``h`` and the four targets are raw demand at ``h+1 .. h+4``. If a
    codec is supplied, residuals ``targets - anchors`` are encoded to 28 Gray
    bits and reconstructed integer centres; otherwise those fields remain
    ``None``. Origin indices must leave room for four future hours.

    Args:
        gpu (str): Canonical GPU stream name.
        origins (np.ndarray): Origin hour indices, shape ``[N]``, int64.
        conditions (np.ndarray): Transformed conditions, shape
            ``[N,18W+11]``.
        target_curve (np.ndarray): Six-GPU hourly demand curve, shape
            ``[T,6]``, float64, in GCU.
        codec (DDAHCodec, optional): Residual codec used to encode targets;
            when omitted, ``bits`` and ``centre_values`` remain ``None``.
        split (str, optional): Split label stored in identity metadata.

    Returns:
        OriginBundle: Validated split bundle with raw anchors/targets and
        optional DDA-H bits/centre values.

    Raises:
        DataError: If GPU, shapes, finiteness, condition width, or origin
            range are invalid.
    """
    if gpu not in GPU_PROFILES:
        raise DataError(f"Unknown GPU stream: {gpu!r}")
    gpu_index = GPU_ORDER.index(gpu)
    origin_array = np.asarray(origins, dtype=np.int64).reshape(-1)
    if origin_array.size < 1:
        raise DataError("origin list is empty")
    y = np.asarray(target_curve, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != NUM_GPU_STREAMS:
        raise DataError(f"target_curve shape must be [N,{NUM_GPU_STREAMS}]")
    if not np.all(np.isfinite(y)):
        raise DataError("target_curve contains non-finite values")
    if np.any(origin_array < 0) or np.any(origin_array + HORIZONS >= y.shape[0]):
        raise DataError("Origin target window exceeds the target curve range")
    cond = np.asarray(conditions)
    if cond.ndim != 2 or cond.shape[0] != origin_array.size:
        raise DataError("conditions row count does not match origins")
    profile = GPU_PROFILES[gpu]
    if cond.shape[1] != profile.condition_dim:
        raise DataError(
            f"conditions width {cond.shape[1]} does not match {gpu} "
            f"condition_dim {profile.condition_dim}"
        )
    # Targets are origin+1..origin+4 for the selected GPU column; anchors use
    # the raw origin-hour demand Y[origin, gpu] for every split.
    targets = y[
        origin_array[:, None] + np.arange(1, HORIZONS + 1, dtype=np.int64)[None, :],
        gpu_index,
    ]
    anchors = y[origin_array, gpu_index]
    bits = None
    centre_values = None
    if codec is not None:
        encoded = codec.encode_residuals(targets - anchors[:, None])
        bits = encoded["bits"]
        centre_values = encoded["reconstructed"]
    identity = {
        "gpu": gpu,
        "split": split,
        "n_origins": int(origin_array.size),
        "origin_min": int(origin_array.min()),
        "origin_max": int(origin_array.max()),
        "window": int(profile.window),
        "condition_dim": int(profile.condition_dim),
        "conditions_dtype": str(cond.dtype),
        "anchor_rule": "RAW_TARGET_DEMAND_ALL_SPLITS",
    }
    return OriginBundle(
        gpu=gpu,
        origins=origin_array,
        conditions=cond,
        anchors=anchors,
        targets=targets,
        split=split,
        bits=bits,
        centre_values=centre_values,
        identity=identity,
    )


def _subsample_origins(start: int, end: int, limit: int | None) -> np.ndarray:
    """Return all origins or a deterministic evenly spaced subset.

    Args:
        start (int): Inclusive start origin hour.
        end (int): Inclusive end origin hour.
        limit (int | None): Optional positive subset size. ``None`` or a limit
            at least the full range length returns every origin.

    Returns:
        np.ndarray: Sorted unique int64 origin indices (rounded evenly spaced
        positions when subsampled).

    Raises:
        DataError: If the range is reversed or ``limit`` is non-positive.
    """
    if end < start:
        raise DataError("split origin range is reversed")
    all_origins = np.arange(int(start), int(end) + 1, dtype=np.int64)
    if limit is None:
        return all_origins
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise DataError("origin limit must be a positive integer")
    if limit >= all_origins.size:
        return all_origins
    positions = np.round(np.linspace(0, all_origins.size - 1, limit)).astype(np.int64)
    return np.unique(all_origins[positions])


def _validate_origin_range(
    name: str, start: int, end: int, profile: GPUProfile, n_hours: int
) -> None:
    """Validate history-window and forecast-horizon bounds for one split.

    The start origin must have ``W - 1`` preceding hours available, and the
    last origin must satisfy ``end + HORIZONS < n_hours`` so all four target
    hours exist. Raises :class:`DataError` with the split name otherwise.
    """
    if start < max(0, int(profile.window) - 1):
        raise DataError(
            f"{name} origin start {start} lacks history for window {profile.window}"
        )
    if end + HORIZONS >= int(n_hours):
        raise DataError(
            f"{name} origin end {end} plus horizon {HORIZONS} exceeds data length {n_hours}"
        )


def prepare_real_data(
    series: HourlyData,
    config: Config = DEFAULT_CONFIG,
    *,
    train_limit: int | None = None,
    validation_limit: int | None = None,
    qac_fit_limit: int | None = None,
    assessment_limit: int | None = None,
    test_limit: int | None = None,
) -> PreparedData:
    """Build train-fitted scaler/codec and causal real-data origin bundles.

    The Condition-R1 standardizer and DDA-H residual codec are fitted on the
    complete configured Train range using raw ``Y[origin, gpu]`` anchors; no
    Validation, Assessment, or Test data enters fitting. Origin limit
    arguments only select deterministic evenly spaced subsets for a bounded
    run; scaler/codec fit data and range semantics stay unchanged. Returned
    conditions are cast to float32, while anchors, targets, and centres stay
    float64 in GCU. Identity metadata records fit counts, limits, selected
    counts, and the raw-anchor rule.

    Args:
        series (HourlyData): Loaded hourly arrays for all six streams.
        config (Config): GPU profile and inclusive split ranges.
        train_limit (int | None): Optional positive cap on train origins used
            for actual optimization steps.
        validation_limit (int | None): Optional cap on Validation origins.
        qac_fit_limit (int | None): Optional cap on QAC Fit origins.
        assessment_limit (int | None): Optional cap on QAC Assessment origins.
        test_limit (int | None): Optional cap on Historical Test origins.

    Returns:
        PreparedData: Fitted transforms and all five causal bundles.

    Raises:
        DataError: If the series is invalid, windows/ranges are out of bounds,
            or any selected split is empty.
    """
    if not isinstance(series, HourlyData):
        raise DataError("series must be an HourlyData instance")
    profile = config.profile
    data_cfg = config.data
    ranges = {
        "train": tuple(data_cfg.train_origins),
        "validation": tuple(data_cfg.validation_origins),
        "qac_fit": tuple(data_cfg.qac_fit_origins),
        "assessment": tuple(data_cfg.assessment_origins),
        "test": tuple(data_cfg.test_origins),
    }
    for name, (start, end) in ranges.items():
        _validate_origin_range(name, start, end, profile, series.n_hours)
    # Fit scaler and codec only once on the complete Train range; bounded-run
    # limits below do not shrink this fitting set.
    train_start, train_end = ranges["train"]
    full_train_origins = np.arange(train_start, train_end + 1, dtype=np.int64)
    raw_train = np.stack(
        [
            build_series_condition(series, int(origin), profile.window)
            for origin in full_train_origins
        ],
        axis=0,
    )
    preprocessor = ConditionPreprocessor(profile.window).fit(raw_train)
    gpu_index = GPU_ORDER.index(profile.name)
    full_train_targets = series.target[
        full_train_origins[:, None] + np.arange(1, HORIZONS + 1)[None, :],
        gpu_index,
    ]
    full_train_anchors = series.target[full_train_origins, gpu_index]
    codec = construct_ddah(full_train_targets - full_train_anchors[:, None])

    # Select causal origin subsets; every bundle shares the same fitted scaler
    # and codec but keeps its own conditions, anchors, and four targets.
    selected_origins = {
        "train": _subsample_origins(train_start, train_end, train_limit),
        "validation": _subsample_origins(
            ranges["validation"][0], ranges["validation"][1], validation_limit
        ),
        "qac_fit": _subsample_origins(
            ranges["qac_fit"][0], ranges["qac_fit"][1], qac_fit_limit
        ),
        "assessment": _subsample_origins(
            ranges["assessment"][0], ranges["assessment"][1], assessment_limit
        ),
        "test": _subsample_origins(
            ranges["test"][0], ranges["test"][1], test_limit
        ),
    }
    bundles = {}
    for split_name, origins in selected_origins.items():
        raw = np.stack(
            [
                build_series_condition(series, int(origin), profile.window)
                for origin in origins
            ],
            axis=0,
        )
        conditions = preprocessor.transform(raw).astype(np.float32)
        bundles[split_name] = build_origin_bundle(
            profile.name,
            origins,
            conditions,
            series.target,
            codec=codec,
            split=split_name,
        )
    limits = {
        "train": train_limit,
        "validation": validation_limit,
        "qac_fit": qac_fit_limit,
        "assessment": assessment_limit,
        "test": test_limit,
    }
    identity = {
        "gpu": profile.name,
        "window": int(profile.window),
        "condition_dim": int(profile.condition_dim),
        "n_hours": int(series.n_hours),
        "bin_seconds": int(data_cfg.bin_seconds),
        "calendar_anchor": data_cfg.calendar_anchor,
        "anchor_rule": "RAW_TARGET_DEMAND_ALL_SPLITS",
        "conditions_dtype": "float32",
        "preprocessor_fit_range": [int(train_start), int(train_end)],
        "preprocessor_fit_count": int(full_train_origins.size),
        "codec_fit_range": [int(train_start), int(train_end)],
        "codec_fit_count": int(full_train_origins.size),
        "limit_kwargs": limits,
        "selected_counts": {
            name: int(bundle.origins.size) for name, bundle in bundles.items()
        },
        "source": dict(series.source),
    }
    return PreparedData(
        series=series,
        profile=profile,
        codec=codec,
        preprocessor=preprocessor,
        train=bundles["train"],
        validation=bundles["validation"],
        qac_fit=bundles["qac_fit"],
        assessment=bundles["assessment"],
        test=bundles["test"],
        split_ranges=ranges,
        identity=identity,
    )
