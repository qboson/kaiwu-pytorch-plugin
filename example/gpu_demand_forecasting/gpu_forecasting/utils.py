"""Shared utilities for DDA-H/Gray coding, PMF handling, and QAC calibration.

This module groups the reusable mathematical utilities that are shared by data
preparation, training, forecasting, metrics, and calibration:

* DDA-H residual codec and seven-bit reflected Gray conversion;
* duplicate-atom merging and empirical PMF construction;
* compact QAC_V1 monotone marginal calibration, including discrete PIT
  interval definitions and endpoint-roundoff handling.

All public functions document input shapes, dtypes, return values, and failure
conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from .config import (
    BITS_PER_HORIZON,
    FIXED_CENTER_RADIUS,
    HORIZONS,
    NEGATIVE_STATES,
    POSITIVE_STATES,
    STATES_PER_HORIZON,
    ZERO_STATE,
    CalibrationConfig,
)

CENTRAL_NEGATIVE: Tuple[int, ...] = tuple(range(-FIXED_CENTER_RADIUS, 0))
CENTRAL_POSITIVE: Tuple[int, ...] = tuple(range(1, FIXED_CENTER_RADIUS + 1))
NEGATIVE_SLOTS: int = NEGATIVE_STATES - len(CENTRAL_NEGATIVE) - 1
POSITIVE_SLOTS: int = POSITIVE_STATES - len(CENTRAL_POSITIVE) - 1
# Each side has slots between the endpoint and the fixed central block:
# negative candidates are endpoint+1 .. -17, positive candidates 17 .. endpoint-1.
MIN_NEGATIVE_ENDPOINT: int = -(FIXED_CENTER_RADIUS + 1) - NEGATIVE_SLOTS
MAX_POSITIVE_ENDPOINT: int = (FIXED_CENTER_RADIUS + 1) + POSITIVE_SLOTS


class EncodingError(RuntimeError):
    """Invalid DDA-H codec, residual, Gray bit, or codec input."""


class MetricError(RuntimeError):
    """Invalid probability mass, atom, or scoring input."""


class CalibrationError(RuntimeError):
    """Invalid calibration nodes, PIT intervals, or probability mass."""


# ---------------------------------------------------------------------------
# PMF helpers shared by calibration, forecasting, and metrics
# ---------------------------------------------------------------------------


def aggregate_duplicate_atoms(pmf, atoms) -> tuple[np.ndarray, np.ndarray]:
    """Merge duplicate physical atoms and normalize the resulting PMF.

    Args:
        pmf (array-like): One-dimensional non-negative masses, shape ``[K]``.
        atoms (array-like): Matching physical atom values, shape ``[K]``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Strictly ascending unique atoms and
        normalized masses with matching shape ``[K_unique]``, dtype float64.

    Raises:
        MetricError: If shapes differ, arrays are empty or non-finite,
            masses are negative, or total mass is not positive.
    """
    probability = np.asarray(pmf, dtype=np.float64)
    values = np.asarray(atoms, dtype=np.float64)
    if probability.shape != values.shape or probability.ndim != 1:
        raise MetricError("PMF and atoms must be one-dimensional arrays of equal shape")
    if probability.size == 0:
        raise MetricError("PMF and atoms must not be empty")
    if not (np.all(np.isfinite(probability)) and np.all(np.isfinite(values))):
        raise MetricError("PMF or atoms contain non-finite values")
    if np.any(probability < 0.0):
        raise MetricError("PMF contains negative mass")
    total = float(probability.sum())
    if total <= 0.0:
        raise MetricError("PMF total mass must be positive")
    normalized = probability / total
    unique_atoms, inverse = np.unique(values, return_inverse=True)
    mass = np.bincount(inverse, weights=normalized, minlength=unique_atoms.size)
    return unique_atoms, mass.astype(np.float64)


def empirical_pmf(values, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Return an empirical ``(atoms, pmf)`` pair for samples, merging duplicates.

    Args:
        values (array-like): Finite sample values, flattened to one dimension.
        weights (array-like, optional): Matching non-negative sample weights;
            uniform weights are used when omitted.

    Returns:
        tuple[np.ndarray, np.ndarray]: Ascending unique atoms and normalized
        probability mass.

    Raises:
        MetricError: If samples or weights are empty, non-finite, have
            mismatched lengths, contain negative weights, or have zero mass.
    """
    samples = np.asarray(values, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        raise MetricError("Cannot form an empirical PMF from no samples")
    if not np.all(np.isfinite(samples)):
        raise MetricError("Samples contain non-finite values")
    if weights is None:
        mass = np.full(samples.size, 1.0 / samples.size, dtype=np.float64)
    else:
        mass = np.asarray(weights, dtype=np.float64).reshape(-1)
        if mass.size != samples.size:
            raise MetricError("weights length does not match samples")
        if not np.all(np.isfinite(mass)) or np.any(mass < 0.0):
            raise MetricError("weights must be finite and non-negative")
        if float(mass.sum()) <= 0.0:
            raise MetricError("weights must have positive total mass")
        mass = mass / float(mass.sum())
    return aggregate_duplicate_atoms(mass, samples)


# ---------------------------------------------------------------------------
# DDA-H residual codec and reflected Gray mapping
# ---------------------------------------------------------------------------


def physical_to_gray_table() -> np.ndarray:
    """Return the seven-bit reflected Gray mapping ``k -> k ^ (k >> 1)``.

    Returns:
        np.ndarray: Integer table of shape ``[128]`` mapping physical state
        code to Gray integer.
    """
    k = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return k ^ (k >> 1)


def gray_to_physical_table() -> np.ndarray:
    """Return the inverse mapping from Gray integer to physical state code.

    Returns:
        np.ndarray: Integer inverse table of shape ``[128]``.
    """
    table = physical_to_gray_table()
    inverse = np.empty_like(table)
    inverse[table] = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return inverse


def gray_inverse_xor(g: np.ndarray) -> np.ndarray:
    """Invert reflected Gray integers by successive XOR shifts.

    Args:
        g (np.ndarray): Gray integers with values in ``0..127``.

    Returns:
        np.ndarray: Physical state codes with the same shape, dtype int64.

    Raises:
        EncodingError: If any Gray integer is outside ``0..127``.
    """
    bits = np.asarray(g, dtype=np.int64).copy()
    if np.any(bits < 0) or np.any(bits >= STATES_PER_HORIZON):
        raise EncodingError("Gray integer out of range 0..127")
    for shift in (1, 2, 4, 8, 16, 32):
        bits ^= bits >> shift
    return bits & (STATES_PER_HORIZON - 1)


def physical_to_gray(k: np.ndarray) -> np.ndarray:
    """Map physical state codes to Gray integers.

    Args:
        k (np.ndarray): Physical state codes with values in ``0..127``.

    Returns:
        np.ndarray: Gray integers with the same shape, dtype int64.

    Raises:
        EncodingError: If any physical code is outside ``0..127``.
    """
    values = np.asarray(k, dtype=np.int64)
    if np.any(values < 0) or np.any(values >= STATES_PER_HORIZON):
        raise EncodingError("Physical state code out of range 0..127")
    return physical_to_gray_table()[values]


def gray_to_physical(g: np.ndarray) -> np.ndarray:
    """Map Gray integers to physical state codes.

    Args:
        g (np.ndarray): Gray integers with values in ``0..127``.

    Returns:
        np.ndarray: Physical state codes with the same shape, dtype int64.

    Raises:
        EncodingError: If any Gray integer is outside ``0..127``.
    """
    values = np.asarray(g, dtype=np.int64)
    if np.any(values < 0) or np.any(values >= STATES_PER_HORIZON):
        raise EncodingError("Gray integer out of range 0..127")
    return gray_to_physical_table()[values]


def integers_to_bits(values: np.ndarray, bits: int = BITS_PER_HORIZON) -> np.ndarray:
    """Expand integers into little-endian bits along a trailing dimension.

    Args:
        values (np.ndarray): Integer values of any shape.
        bits (int): Number of bits per integer; must be positive.

    Returns:
        np.ndarray: Binary values of shape ``values.shape + (bits,)`` as
        float32.

    Raises:
        EncodingError: If ``bits`` is not positive.
    """
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
        raise EncodingError("bits must be a positive integer")
    array = np.asarray(values, dtype=np.int64)
    shifts = np.arange(bits, dtype=np.int64)
    return ((array[..., None] >> shifts) & 1).astype(np.float32)


def _validated_binary_bits(bits: np.ndarray) -> np.ndarray:
    """Validate numeric 0/1 bits before any integer conversion.

    Args:
        bits (np.ndarray): Candidate binary values.

    Returns:
        np.ndarray: Validated int64 copy-like array of 0/1 values.

    Raises:
        EncodingError: If the input is not a finite numeric 0/1 array.
    """
    raw = np.asarray(bits)
    if raw.ndim < 1:
        raise EncodingError("bits must have at least one dimension")
    if raw.dtype.kind not in ("b", "i", "u", "f"):
        raise EncodingError("Gray bits must be numeric 0/1 values")
    if raw.dtype.kind == "f" and not np.all(np.isfinite(raw)):
        raise EncodingError("Gray bits contain non-finite values")
    if not np.all((raw == 0) | (raw == 1)):
        raise EncodingError("Gray bits must be 0 or 1")
    return raw.astype(np.int64)


def bits_to_integers(bits: np.ndarray, bits_per_value: int = BITS_PER_HORIZON) -> np.ndarray:
    """Fold validated little-endian binary bits into integers.

    Args:
        bits (np.ndarray): Binary array whose last dimension is divisible by
            ``bits_per_value``.
        bits_per_value (int): Bits per output integer.

    Returns:
        np.ndarray: Integer array of shape ``bits.shape[:-1] + [K]``.

    Raises:
        EncodingError: If the bit width is invalid, the trailing dimension is
            not divisible, or input values are not finite 0/1 values.
    """
    if isinstance(bits_per_value, bool) or not isinstance(bits_per_value, int) or bits_per_value < 1:
        raise EncodingError("bits_per_value must be positive")
    raw = np.asarray(bits)
    if raw.ndim < 1:
        raise EncodingError("bits must have at least one dimension")
    if raw.shape[-1] % bits_per_value != 0:
        raise EncodingError("Bit dimension is not divisible by bits_per_value")
    array = _validated_binary_bits(raw)
    shape = array.shape[:-1] + (array.shape[-1] // bits_per_value, bits_per_value)
    grouped = array.reshape(shape)
    shifts = np.arange(bits_per_value, dtype=np.int64)
    return (grouped * (1 << shifts)).sum(axis=-1)


def codes_to_gray_bits(codes: np.ndarray) -> np.ndarray:
    """Map physical state codes ``[N,4]`` to 28 visible Gray bits.

    Args:
        codes (np.ndarray): Physical state codes with shape ``[N,4]`` and
            values in ``0..127``.

    Returns:
        np.ndarray: Float32 Gray-bit matrix of shape ``[N,28]``, with seven
        little-endian bits per horizon.

    Raises:
        EncodingError: If the shape is not ``[N,4]`` or codes are out of range.
    """
    array = np.asarray(codes, dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != HORIZONS:
        raise EncodingError(f"codes shape must be [N,{HORIZONS}], got {array.shape}")
    bits = integers_to_bits(physical_to_gray(array))
    return bits.reshape(array.shape[0], HORIZONS * BITS_PER_HORIZON).astype(np.float32)


def gray_bits_to_codes(bits: np.ndarray, n_horizons: int = HORIZONS) -> np.ndarray:
    """Map 28 visible Gray bits ``[N,28]`` to physical state codes ``[N,4]``.

    Args:
        bits (np.ndarray): Binary Gray-bit matrix of shape ``[N,28]``; values
            must be finite numeric 0/1 values.
        n_horizons (int): Number of forecast horizons; default is four.

    Returns:
        np.ndarray: Physical state code matrix of shape ``[N,n_horizons]``,
        dtype int64, values in ``0..127``.

    Raises:
        EncodingError: If shape, dtype, or binary values are invalid.
    """
    raw = np.asarray(bits)
    expected = int(n_horizons) * BITS_PER_HORIZON
    if raw.ndim != 2 or raw.shape[1] != expected:
        raise EncodingError(f"bits shape must be [N,{expected}], got {raw.shape}")
    array = _validated_binary_bits(raw)
    gray = bits_to_integers(array)
    return gray_to_physical(gray)


def physical_atoms_from_centres(anchor: float, centres: np.ndarray) -> np.ndarray:
    """Decode residual centres to non-negative physical demand values.

    Args:
        anchor (float): Origin-hour raw demand anchor in GCU.
        centres (np.ndarray): Residual centre values with any shape.

    Returns:
        np.ndarray: Float64 ``max(0, anchor + centres)`` with matching shape.
    """
    values = np.asarray(centres, dtype=np.float64)
    return np.maximum(0.0, float(anchor) + values)


def _lex_choice(
    candidates: np.ndarray,
    gain: np.ndarray,
    min_dist: np.ndarray,
    available: np.ndarray,
) -> int:
    """Choose the deterministic DDA-H candidate by frozen lexicographic order."""
    indices = np.flatnonzero(available)
    if indices.size == 0:
        raise EncodingError("DDA-H greedy construction has no available candidate")
    values = candidates[indices]
    keys = (values, np.abs(values), -min_dist[indices], -gain[indices])
    order = np.lexsort(keys)
    return int(indices[order[0]])


def _greedy_side(
    residual_side: np.ndarray,
    *,
    fixed_centres: list[int],
    candidate_range: Tuple[int, int],
    slots: int,
) -> list[int]:
    """Choose tail centres with the deterministic maximum-coverage greedy rule."""
    residuals = np.asarray(residual_side, dtype=np.float64)
    if residuals.size == 0:
        raise EncodingError("DDA-H side has no training residuals")
    low, high = candidate_range
    candidates = np.arange(low, high + 1, dtype=np.int64)
    if candidates.size < slots:
        raise EncodingError(
            "DDA-H training residual support is too narrow for fixed tail states"
        )
    centres = [int(x) for x in fixed_centres]
    fixed = np.asarray(fixed_centres, dtype=np.float64)
    distance = np.min(np.abs(residuals[:, None] - fixed[None, :]), axis=1)
    available = np.ones(candidates.size, dtype=bool)
    for _ in range(int(slots)):
        difference = np.abs(residuals[:, None] - candidates[None, :])
        improvement = np.maximum(0.0, distance[:, None] - difference)
        gain = improvement.sum(axis=0)
        centre_array = np.asarray(centres, dtype=np.float64)
        min_distance = np.min(
            np.abs(candidates[:, None] - centre_array[None, :]), axis=1
        )
        pick = _lex_choice(candidates, gain, min_distance, available)
        centre = int(candidates[pick])
        centres.append(centre)
        available[pick] = False
        distance = np.minimum(distance, np.abs(residuals - float(centre)))
    return centres


def _endpoint(residual_h: np.ndarray) -> Tuple[int, int]:
    """Return outward-rounded training extrema that can hold fixed tail states."""
    residuals = np.asarray(residual_h, dtype=np.float64)
    if residuals.size == 0 or not np.all(np.isfinite(residuals)):
        raise EncodingError("Training residuals are empty or contain non-finite values")
    negative = int(np.floor(float(np.min(residuals))))
    positive = int(np.ceil(float(np.max(residuals))))
    if negative > MIN_NEGATIVE_ENDPOINT or positive < MAX_POSITIVE_ENDPOINT:
        raise EncodingError(
            "Training residuals must span at least "
            f"[{MIN_NEGATIVE_ENDPOINT}, {MAX_POSITIVE_ENDPOINT}] to construct "
            f"the fixed DDA-H support; got [{negative}, {positive}]"
        )
    return negative, positive


def construct_ddah(train_residuals: np.ndarray) -> "DDAHCodec":
    """Construct the fixed 4x128 DDA-H codec from training residuals only.

    Args:
        train_residuals (np.ndarray): Training residuals with shape ``[N,4]``
            ordered H1..H4, in GCU.

    Returns:
        DDAHCodec: Codec containing strictly increasing integer centres with
        shape ``[4,128]``.

    Raises:
        EncodingError: If residuals are non-finite, shaped incorrectly, or
            too narrow to populate the fixed tail states.
    """
    residuals = np.asarray(train_residuals, dtype=np.float64)
    if residuals.ndim != 2 or residuals.shape[1] != HORIZONS:
        raise EncodingError(
            f"Train residuals shape must be [N,{HORIZONS}], got {residuals.shape}"
        )
    if not np.all(np.isfinite(residuals)):
        raise EncodingError("Train residuals contain non-finite values")

    centre_rows = []
    for horizon in range(HORIZONS):
        negative_endpoint, positive_endpoint = _endpoint(residuals[:, horizon])
        negative_fixed = [negative_endpoint] + list(CENTRAL_NEGATIVE) + [0]
        positive_fixed = [0] + list(CENTRAL_POSITIVE) + [positive_endpoint]
        negative_selected = _greedy_side(
            residuals[residuals[:, horizon] < 0.0, horizon],
            fixed_centres=negative_fixed,
            candidate_range=(negative_endpoint + 1, -(FIXED_CENTER_RADIUS + 1)),
            slots=NEGATIVE_SLOTS,
        )
        positive_selected = _greedy_side(
            residuals[residuals[:, horizon] > 0.0, horizon],
            fixed_centres=positive_fixed,
            candidate_range=(FIXED_CENTER_RADIUS + 1, positive_endpoint - 1),
            slots=POSITIVE_SLOTS,
        )
        negative = sorted(x for x in negative_selected if x < 0)
        positive = sorted(x for x in positive_selected if x > 0)
        if len(negative) != NEGATIVE_STATES or len(positive) != POSITIVE_STATES:
            raise EncodingError("DDA-H centre counts do not match the fixed layout")
        centre_rows.append(np.asarray(negative + [0] + positive, dtype=np.int64))
    return DDAHCodec.from_centres(np.stack(centre_rows, axis=0))


@dataclass
class DDAHCodec:
    """Discrete demand-aware horizon codec with 128 integer centres per horizon.

    Args:
        centres (np.ndarray): Integer array of shape ``[4,128]``.
    """

    centres: np.ndarray
    edges: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        """Validate centre layout and compute midpoint bin edges."""
        values = np.asarray(self.centres, dtype=np.int64)
        if values.shape != (HORIZONS, STATES_PER_HORIZON):
            raise EncodingError(
                f"centres shape must be [{HORIZONS},{STATES_PER_HORIZON}]"
            )
        for horizon in range(HORIZONS):
            row = values[horizon]
            if not np.all(np.diff(row) > 0):
                raise EncodingError(f"H{horizon + 1} centres are not strictly increasing")
            if int(np.sum(row < 0)) != NEGATIVE_STATES:
                raise EncodingError(f"H{horizon + 1} negative state count is wrong")
            if int(np.sum(row > 0)) != POSITIVE_STATES:
                raise EncodingError(f"H{horizon + 1} positive state count is wrong")
            if int(row[ZERO_STATE]) != 0:
                raise EncodingError(f"H{horizon + 1} zero state is not 0")
            fixed = np.arange(-FIXED_CENTER_RADIUS, FIXED_CENTER_RADIUS + 1)
            if not np.all(np.isin(fixed, row)):
                raise EncodingError(
                    f"H{horizon + 1} is missing fixed centres -16..16"
                )
        self.centres = values
        internal = (
            values[:, :-1].astype(np.float64) + values[:, 1:].astype(np.float64)
        ) / 2.0
        edges = np.empty((HORIZONS, STATES_PER_HORIZON + 1), dtype=np.float64)
        edges[:, 0] = -np.inf
        edges[:, 1:-1] = internal
        edges[:, -1] = np.inf
        self.edges = edges

    @classmethod
    def from_centres(cls, centres: np.ndarray) -> "DDAHCodec":
        """Construct a codec from a ``[4,128]`` integer centre table."""
        return cls(centres=np.asarray(centres, dtype=np.int64))

    def encode_residuals(self, values: np.ndarray) -> dict:
        """Encode residuals by nearest centre and return codes and Gray bits.

        Args:
            values (np.ndarray): Residual values with shape ``[N,4]``, in GCU.

        Returns:
            dict: Keys ``codes`` ``[N,4]```, ``bits`` ``[N,28]`` float32,
            ``reconstructed`` ``[N,4]``, ``outside_low``/``outside_high``
            boolean masks, and ``n_outside`` count.

        Raises:
            EncodingError: If input shape is invalid or values are non-finite.
        """
        residuals = np.asarray(values, dtype=np.float64)
        if residuals.ndim != 2 or residuals.shape[1] != HORIZONS:
            raise EncodingError(f"Encoding input shape must be [N,{HORIZONS}]")
        if not np.all(np.isfinite(residuals)):
            raise EncodingError("Encoding input contains non-finite values")
        codes = np.empty(residuals.shape, dtype=np.int64)
        outside_low = np.zeros(residuals.shape, dtype=bool)
        outside_high = np.zeros(residuals.shape, dtype=bool)
        for horizon in range(HORIZONS):
            centres = self.centres[horizon].astype(np.float64)
            index = np.searchsorted(centres, residuals[:, horizon], side="left")
            lo = np.clip(index - 1, 0, STATES_PER_HORIZON - 1)
            hi = np.clip(index, 0, STATES_PER_HORIZON - 1)
            lower_distance = np.abs(residuals[:, horizon] - centres[lo])
            upper_distance = np.abs(residuals[:, horizon] - centres[hi])
            codes[:, horizon] = np.where(lower_distance <= upper_distance, lo, hi)
            outside_low[:, horizon] = residuals[:, horizon] < centres[0]
            outside_high[:, horizon] = residuals[:, horizon] > centres[-1]
        reconstructed = self.decode_codes(codes)
        return {
            "codes": codes,
            "bits": codes_to_gray_bits(codes),
            "reconstructed": reconstructed,
            "outside_low": outside_low,
            "outside_high": outside_high,
            "n_outside": int(np.sum(outside_low | outside_high)),
        }

    def decode_codes(self, codes: np.ndarray) -> np.ndarray:
        """Map physical state codes to residual centre values.

        Args:
            codes (np.ndarray): Physical state codes with shape ``[N,4]``.

        Returns:
            np.ndarray: Float64 residual centres with shape ``[N,4]``.

        Raises:
            EncodingError: If shape is invalid or codes are outside ``0..127``.
        """
        array = np.asarray(codes)
        if array.ndim != 2 or array.shape[1] != HORIZONS:
            raise EncodingError(f"codes shape must be [N,{HORIZONS}]")
        values = array.astype(np.int64)
        if np.any((values < 0) | (values >= STATES_PER_HORIZON)):
            raise EncodingError("Physical state code out of range 0..127")
        return np.stack(
            [self.centres[h][values[:, h]] for h in range(HORIZONS)], axis=1
        ).astype(np.float64)

    def decode_bits(self, bits: np.ndarray) -> np.ndarray:
        """Map 28 visible Gray bits to residual centre values."""
        return self.decode_codes(gray_bits_to_codes(bits))

    def decode_demand(self, codes: np.ndarray, anchor: float) -> np.ndarray:
        """Map physical state codes to non-negative demand.

        Args:
            codes (np.ndarray): Physical state codes with shape ``[N,4]``.
            anchor (float): Raw origin-hour demand ``Y[origin,gpu]`` in GCU.

        Returns:
            np.ndarray: Float64 demand values ``max(0, anchor + centre)`` with
            shape ``[N,4]``.
        """
        return np.maximum(0.0, float(anchor) + self.decode_codes(codes))

    def physical_atoms(self, anchor: float) -> np.ndarray:
        """Return all physical demand atoms ``[4,128]`` for one anchor."""
        return np.stack(
            [
                physical_atoms_from_centres(anchor, self.centres[h])
                for h in range(HORIZONS)
            ],
            axis=0,
        )


# ---------------------------------------------------------------------------
# Compact QAC_V1 monotone marginal calibration
# ---------------------------------------------------------------------------

QAC_ALGORITHM_ID = "QAC_V1"
PIT_COINCIDENCE_ULPS = 64
# A normalized float64 PMF with at most 128 atoms can have a partial sum
# slightly outside [0, 1] purely from summation rounding (bounded by a small
# multiple of machine epsilon, ~1e-14 here). Only endpoints within this
# representation tolerance are snapped; substantive out-of-range input is
# still rejected.
PIT_BOUNDARY_ATOL = 256.0 * float(np.finfo(np.float64).eps)


def validate_nodes(nodes) -> np.ndarray:
    """Validate fixed calibration CDF nodes.

    Args:
        nodes (array-like): One-dimensional increasing node probabilities
            starting at 0 and ending at 1.

    Returns:
        np.ndarray: Float64 validated node array.

    Raises:
        CalibrationError: If shape, finiteness, endpoints, or ordering is bad.
    """
    values = np.asarray(nodes, dtype=np.float64)
    if values.ndim != 1 or values.size < 3:
        raise CalibrationError("nodes must be 1D with at least 3 entries")
    if not np.all(np.isfinite(values)):
        raise CalibrationError("nodes contain non-finite values")
    if values[0] != 0.0 or values[-1] != 1.0:
        raise CalibrationError("node endpoints must be 0 and 1")
    if np.any(np.diff(values) <= 0.0):
        raise CalibrationError("nodes must be strictly increasing")
    return values


def _snap_unit_endpoint(value: float, *, name: str) -> float:
    """Snap only float-rounding endpoint excursions, rejecting real outliers."""
    number = float(value)
    if not np.isfinite(number):
        raise CalibrationError(f"{name} is non-finite")
    if -PIT_BOUNDARY_ATOL <= number < 0.0:
        return 0.0
    if 1.0 < number <= 1.0 + PIT_BOUNDARY_ATOL:
        return 1.0
    if number < 0.0 or number > 1.0:
        raise CalibrationError(f"{name} falls outside [0,1]")
    return number


def _snap_unit_array(values, *, name: str) -> np.ndarray:
    """Validate a unit-interval array, snapping only rounding-level endpoints."""
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise CalibrationError(f"{name} contains non-finite values")
    if np.any(array < -PIT_BOUNDARY_ATOL) or np.any(array > 1.0 + PIT_BOUNDARY_ATOL):
        raise CalibrationError(f"{name} falls outside [0,1]")
    snapped = np.where(array < 0.0, 0.0, array)
    return np.where(snapped > 1.0, 1.0, snapped)


def monotone_map(u, nodes, values=None) -> np.ndarray:
    """Evaluate a piecewise-linear monotone CDF map; identity if values omitted.

    Args:
        u (array-like): Input CDF probabilities, snapped only for rounding-level
            endpoint excursions outside ``[0,1]``.
        nodes (array-like): Fixed increasing CDF knots from 0 to 1.
        values (array-like, optional): Mapped values at ``nodes``; identity
            map is used when omitted.

    Returns:
        np.ndarray: Mapped values with the same shape as ``u``.

    Raises:
        CalibrationError: If inputs or mapping values are non-finite, knots or
            values are invalid, endpoints move, or mapping is decreasing.
    """
    x = _snap_unit_array(u, name="mapping input")
    grid = validate_nodes(nodes)
    mapped = grid.copy() if values is None else np.asarray(values, dtype=np.float64)
    if mapped.shape != grid.shape:
        raise CalibrationError("nodes and mapping values have different shapes")
    if not np.all(np.isfinite(mapped)):
        raise CalibrationError("mapping values contain non-finite values")
    if mapped[0] != 0.0 or mapped[-1] != 1.0:
        raise CalibrationError("mapping endpoints must be fixed at 0 and 1")
    if np.any(np.diff(mapped) < 0.0):
        raise CalibrationError("mapping is not monotone")
    return np.interp(x, grid, mapped)


def pit_interval(
    pmf,
    atoms,
    y: float,
    *,
    coincidence_ulps: int = PIT_COINCIDENCE_ULPS,
) -> tuple[float, float, float]:
    """Return ``(F(y-), F(y), jump)`` with an atom coincidence guard.

    Args:
        pmf (array-like): One-dimensional probability masses.
        atoms (array-like): Matching physical atom values.
        y (float): Observed demand value.
        coincidence_ulps (int): ULP-scale coincidence guard for float atoms.

    Returns:
        tuple[float, float, float]: Strict lower bound, upper bound, and
        probability jump at the observation.

    Raises:
        CalibrationError: If observation, guard, or endpoints are invalid.
    """
    values, probability = aggregate_duplicate_atoms(pmf, atoms)
    observation = float(y)
    if not np.isfinite(observation):
        raise CalibrationError("observation is non-finite")
    ulps = int(coincidence_ulps)
    if ulps < 0:
        raise CalibrationError("coincidence_ulps must be non-negative")
    scale = max(1.0, abs(observation), float(np.max(np.abs(values))))
    tolerance = 0.0 if ulps == 0 else float(ulps) * float(np.spacing(scale))
    below = values < observation - tolerance
    coincident = (values >= observation - tolerance) & (
        values <= observation + tolerance
    )
    f_less = _snap_unit_endpoint(
        float(np.sum(probability[below])), name="PIT lower endpoint"
    )
    jump_sum = float(np.sum(probability[coincident]))
    f_le = _snap_unit_endpoint(f_less + jump_sum, name="PIT upper endpoint")
    jump = f_le - f_less
    if jump < 0.0:
        if jump >= -PIT_BOUNDARY_ATOL:
            jump = 0.0
        else:
            raise CalibrationError("PIT probability jump is negative")
    return f_less, f_le, jump


def analytic_pit_cdf(f_less: float, jump: float, u: float) -> float:
    """Conditional CDF of the randomized PIT at ``u``."""
    if jump <= 0.0:
        return 1.0 if float(u) >= float(f_less) else 0.0
    return float(np.clip((float(u) - float(f_less)) / float(jump), 0.0, 1.0))


def fit_raw_map(
    f_less: np.ndarray,
    jump: np.ndarray,
    nodes,
    *,
    shrinkage: float = 0.50,
    min_fit_pits: int = 64,
) -> dict:
    """Fit fixed knots to randomized discrete PIT intervals and shrink to identity.

    Args:
        f_less (np.ndarray): PIT lower bounds with shape ``[M]``.
        jump (np.ndarray): PIT probability jumps with shape ``[M]``.
        nodes (array-like): Fixed increasing CDF knots from 0 to 1.
        shrinkage (float): Shrinkage weight in ``[0,1]`` toward identity.
        min_fit_pits (int): Minimum required number of fitted intervals.

    Returns:
        dict: Fitted raw and shrunk map values with diagnostic metadata.

    Raises:
        CalibrationError: If inputs are mismatched, non-finite, out of range,
            too few, or produce a non-monotone map.
    """
    grid = validate_nodes(nodes)
    lower = np.asarray(f_less, dtype=np.float64)
    width = np.asarray(jump, dtype=np.float64)
    if lower.shape != width.shape or lower.ndim != 1:
        raise CalibrationError("PIT interval shapes do not match")
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(width))):
        raise CalibrationError("PIT intervals contain non-finite values")
    if np.any(width < 0.0):
        raise CalibrationError("PIT intervals contain negative width")
    lower = _snap_unit_array(lower, name="PIT lower endpoint")
    upper = lower + width
    if np.any(upper > 1.0 + PIT_BOUNDARY_ATOL):
        raise CalibrationError("PIT interval upper bound exceeds 1")
    # Absorb only summation-roundoff overshoot at the upper endpoint.
    upper = np.where(upper > 1.0, 1.0, upper)
    width = np.maximum(upper - lower, 0.0)
    if int(min_fit_pits) < 1 or lower.size < int(min_fit_pits):
        raise CalibrationError(
            f"Fit PIT count {lower.size} is below the minimum {min_fit_pits}"
        )
    if not 0.0 <= float(shrinkage) <= 1.0:
        raise CalibrationError("shrinkage must lie in [0,1]")
    raw = np.empty(grid.size, dtype=np.float64)
    has_jump = width > 0.0
    for index, level in enumerate(grid):
        conditional = np.zeros(lower.size, dtype=np.float64)
        conditional[has_jump] = np.clip(
            (level - lower[has_jump]) / width[has_jump], 0.0, 1.0
        )
        conditional[~has_jump] = (level >= lower[~has_jump]).astype(np.float64)
        raw[index] = float(np.mean(conditional))
    raw[0], raw[-1] = 0.0, 1.0
    raw = np.maximum.accumulate(raw)
    values = (1.0 - float(shrinkage)) * grid + float(shrinkage) * raw
    values[0], values[-1] = 0.0, 1.0
    if np.any(np.diff(values) < 0.0):
        raise CalibrationError("shrunk map is not monotone")
    return {
        "algorithm_id": QAC_ALGORITHM_ID,
        "nodes": [float(x) for x in grid],
        "raw_values": [float(x) for x in raw],
        "values": [float(x) for x in values],
        "shrinkage": float(shrinkage),
        "n_fit_pits": int(lower.size),
        "node_search_performed": False,
        "shrinkage_search_performed": False,
        "endpoints_pinned": True,
        "monotone": True,
    }


def fit_map_from_pits(
    pits: np.ndarray,
    nodes,
    *,
    shrinkage: float = 0.50,
    min_fit_pits: int = 64,
) -> dict:
    """Fit deterministic PITs (zero jump) for a compact calibration check."""
    values = np.asarray(pits, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise CalibrationError("invalid deterministic PIT")
    return fit_raw_map(
        values,
        np.zeros_like(values),
        nodes,
        shrinkage=shrinkage,
        min_fit_pits=min_fit_pits,
    )


def calibrate_pmf(
    pmf,
    atoms,
    nodes,
    values=None,
    *,
    mass_atol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply a monotone CDF map while keeping mass on existing physical atoms.

    Args:
        pmf (array-like): Input probability masses.
        atoms (array-like): Matching physical atom values.
        nodes (array-like): Fixed CDF knots.
        values (array-like, optional): Mapping values; identity when omitted.
        mass_atol (float): Allowed mass-conservation error before correction.

    Returns:
        tuple[np.ndarray, np.ndarray, dict]: Unique atoms, calibrated masses,
        and diagnostics.

    Raises:
        CalibrationError: If PMF/atoms are invalid, mapping fails, or mass
            error exceeds ``mass_atol``.
    """
    unique_atoms, probability = aggregate_duplicate_atoms(pmf, atoms)
    if values is None:
        return (
            unique_atoms,
            probability.copy(),
            {"identity_map": True, "n_input_atoms": int(unique_atoms.size)},
        )
    cdf = np.cumsum(probability)
    cdf_previous = np.concatenate(([0.0], cdf[:-1]))
    mapped_previous = monotone_map(cdf_previous, nodes, values)
    mapped_current = monotone_map(cdf, nodes, values)
    calibrated = np.maximum(mapped_current - mapped_previous, 0.0)
    mass_error = float(abs(calibrated.sum() - 1.0))
    if mass_error > float(mass_atol):
        raise CalibrationError(
            f"calibrated mass error {mass_error} exceeds tolerance {mass_atol}"
        )
    calibrated[-1] += 1.0 - float(calibrated.sum())
    calibrated = np.maximum(calibrated, 0.0)
    return unique_atoms, calibrated, {
        "algorithm_id": QAC_ALGORITHM_ID,
        "n_input_atoms": int(unique_atoms.size),
        "n_new_atoms": 0,
        "support_preserved": True,
        "mass_after": float(calibrated.sum()),
        "mass_error_before_correction": mass_error,
        "nonnegative": bool(np.all(calibrated >= 0.0)),
        "endpoint_pinned": True,
        "monotone": True,
    }


def fit_qac_from_observations(
    pmfs_and_atoms,
    y_values,
    *,
    config: CalibrationConfig | None = None,
) -> dict:
    """Fit one QAC map from ``[(atoms, pmf), ...]`` and matching observations.

    Args:
        pmfs_and_atoms (sequence[tuple[np.ndarray, np.ndarray]]): Pairs of
            physical atoms and probability masses used for fitting.
        y_values (sequence[float]): Matching observed demand values.
        config (CalibrationConfig, optional): Calibration settings; defaults
            to fixed QAC_V1 nodes, shrinkage, and minimum pit count.

    Returns:
        dict: Fitted map values and diagnostic metadata.

    Raises:
        CalibrationError: If lengths mismatch, no observations are supplied,
            PIT computation fails, or the fitted map fails validation.
    """
    cfg = config or CalibrationConfig()
    if len(pmfs_and_atoms) != len(y_values):
        raise CalibrationError("PMF count and observation count differ")
    if not pmfs_and_atoms:
        raise CalibrationError("At least one fitting observation is required")
    lower, width = [], []
    for (atoms, pmf), observation in zip(pmfs_and_atoms, y_values):
        lo, hi, jump = pit_interval(
            pmf,
            atoms,
            observation,
            coincidence_ulps=cfg.pit_coincidence_ulps,
        )
        lower.append(lo)
        width.append(jump)
    return fit_raw_map(
        np.asarray(lower),
        np.asarray(width),
        cfg.nodes,
        shrinkage=cfg.shrinkage,
        min_fit_pits=cfg.min_fit_pits,
    )


def calibration_pit(pmf, atoms, y: float, values=None, nodes=None) -> float:
    """Return the midpoint of the calibrated PIT for diagnostics."""
    grid = (
        np.asarray(nodes, dtype=np.float64)
        if nodes is not None
        else CalibrationConfig().nodes
    )
    unique_atoms, calibrated, _ = calibrate_pmf(pmf, atoms, grid, values)
    lo, hi, _ = pit_interval(calibrated, unique_atoms, y)
    return float(lo + 0.5 * (hi - lo))
