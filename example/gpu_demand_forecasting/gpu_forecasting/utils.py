"""Shared numerical utilities: PMF helpers, DDA-H/Gray coding, and QAC.

This module groups the reusable mathematical utilities shared by data
preparation, forecasting, metrics, and calibration, organized in three
sections:

* duplicate-physical-atom merging and empirical PMF construction;
* DDA-H residual codec (four horizons x 128 integer centres) and seven-bit
  little-endian reflected Gray conversion;
* compact QAC_V1 monotone marginal calibration, including discrete PIT
  interval definitions, ULP-scale atom coincidence, endpoint-roundoff guards,
  fixed-knot fitting, and support-preserving mass reallocation.

All quantities are dimensionless probabilities or integer state codes unless
explicitly labelled GCU (demand/residual centres). Public functions document
array shapes, dtypes, units, return values, and failure conditions.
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

# Fixed central integer centres kept in every DDA-H horizon. Together with the
# zero state (code 64) they occupy 33 of the 128 physical states; the remaining
# 47 negative and 46 positive tail slots are filled greedily from Train data.
CENTRAL_NEGATIVE: Tuple[int, ...] = tuple(range(-FIXED_CENTER_RADIUS, 0))
CENTRAL_POSITIVE: Tuple[int, ...] = tuple(range(1, FIXED_CENTER_RADIUS + 1))
NEGATIVE_SLOTS: int = NEGATIVE_STATES - len(CENTRAL_NEGATIVE) - 1
POSITIVE_SLOTS: int = POSITIVE_STATES - len(CENTRAL_POSITIVE) - 1
# Tail candidates lie between the outward-rounded endpoint and the fixed
# central block: negative endpoint+1 .. -17 (47 slots) and positive 17 ..
# endpoint-1 (46 slots). The smallest legal supports are therefore [-64, 63]
# (negative -17 - 47 = -64; positive 17 + 46 = 63).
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

    Input masses are first divided by their positive sum (so frequency counts
    are accepted), then masses sharing an identical physical atom are summed
    with ``np.unique``/``np.bincount``. Output atoms are ascending in input
    units (GCU for demand atoms).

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

    Samples are flattened; if weights are omitted each sample gets equal mass
    ``1/N``, otherwise non-negative weights are normalized to sum to one.
    Duplicate values become one physical atom with combined mass.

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

    Physical state code ``k`` in 0..127 maps to Gray integer ``g = k ^ (k >> 1)``;
    code 64 (zero residual) maps to Gray integer 96. The table is used to
    reorder Gray-indexed PMFs onto physical state codes.

    Returns:
        np.ndarray: Integer table of shape ``[128]`` mapping physical state
        code to Gray integer.
    """
    k = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return k ^ (k >> 1)


def gray_to_physical_table() -> np.ndarray:
    """Return the inverse mapping from Gray integer to physical state code.

    The inverse permutation satisfies ``inverse[g] = k`` where
    ``g = k ^ (k >> 1)`` for ``k`` in 0..127.

    Returns:
        np.ndarray: Integer inverse table of shape ``[128]``.
    """
    table = physical_to_gray_table()
    inverse = np.empty_like(table)
    inverse[table] = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return inverse


def gray_inverse_xor(g: np.ndarray) -> np.ndarray:
    """Invert reflected Gray integers by successive XOR shifts.

    Applies cumulative right-XOR shifts 1, 2, 4, 8, 16, 32 to recover the
    physical state code from a seven-bit reflected Gray integer.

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

    Bit position ``j`` (starting at 0) is ``(value >> j) & 1``; returned float32
    values are 0.0 or 1.0.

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

    Consecutive groups of ``bits_per_value`` bit columns form one integer;
    inverse of :func:`integers_to_bits` for valid 0/1 inputs.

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

    Each row contains 4 horizons x 7 bits = 28 columns. Within each horizon,
    the seven little-endian bits encode the reflected Gray integer of that
    horizon's physical code, so column order is H1 bits 0..6, H2 bits 0..6,
    H3 bits 0..6, H4 bits 0..6.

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

    Input bits are validated as finite numeric 0/1 values before integer
    conversion; each horizon group is folded little-endian into a Gray integer
    and inverse-mapped to its physical state code 0..127.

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

    Returns ``max(0, anchor + centres)`` elementwise. Clamping happens only in
    the physical demand domain after decoding; several residual centres can
    therefore collapse onto the same physical value (for example 0 GCU).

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
    """Choose one DDA-H candidate by deterministic lexicographic priority.

    Selection priority is: largest coverage gain, largest minimum distance to
    already selected centres, smallest absolute integer value, then smallest
    integer value. Only candidates with ``available=True`` are considered.
    """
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
    """Choose tail centres with the deterministic maximum-coverage rule.

    For each of ``slots`` iterations, candidate integer centres in
    ``candidate_range`` (inclusive) are scored by total reduction in distance
    from residual samples to the nearest fixed/selected centre. The best
    candidate is chosen by :func:`_lex_choice`, marked unavailable, and the
    per-sample nearest-centre distance is updated. All ``slots`` are filled;
    the caller supplies a range with at least ``slots`` integers.

    Args:
        residual_side (np.ndarray): Strictly one-sign residuals for one horizon
            (negative side values < 0 or positive side values > 0), in GCU.
        fixed_centres (list[int]): Endpoint, fixed central centres, zero, and
            (for the positive side) the opposite endpoint already chosen.
        candidate_range (Tuple[int, int]): Inclusive integer candidate bounds.
        slots (int): Number of additional centres to select (47 negative or
            46 positive for the configured geometry).

    Returns:
        list[int]: Fixed centres plus newly selected integer centres.

    Raises:
        EncodingError: If residuals are empty, candidates are too narrow, or
            no candidate remains.
    """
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
    """Return outward-rounded training extrema that can hold fixed tail states.

    Negative endpoint is ``floor(min(residuals))`` and positive endpoint is
    ``ceil(max(residuals))``. They must lie at or beyond the minimum legal
    support ``[MIN_NEGATIVE_ENDPOINT, MAX_POSITIVE_ENDPOINT] = [-64, 63]`` so
    that all 47 negative and 46 positive tail slots between each endpoint and
    the fixed central block have distinct integer candidates. Returns integer
    endpoints ``(negative, positive)`` in GCU; raises :class:`EncodingError`
    for empty/non-finite residuals or a narrower support.
    """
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

    For each horizon, the 128 centres consist of:

    * one outward-rounded negative endpoint and one positive endpoint (2);
    * fixed central integer centres ``-16..-1`` and ``1..16`` (32);
    * zero centre (1);
    * 47 greedily selected negative tail centres strictly between the negative
      endpoint and -17, and 46 positive tail centres between 17 and the
      positive endpoint.

    This sums to 64 negative states (codes 0..63), code 64 = zero residual,
    and 63 positive states (codes 65..127). Train residuals must therefore
    span at least ``[-64, 63]`` GCU. Centres are integer GCU residual values.

    Args:
        train_residuals (np.ndarray): Training residuals ``targets - anchors``
            with shape ``[N,4]`` ordered H1..H4, in GCU.

    Returns:
        DDAHCodec: Validated codec with strictly increasing integer centres
        shape ``[4,128]`` and midpoint edges shape ``[4,129]``.

    Raises:
        EncodingError: If residuals are non-finite or not ``[N,4]``, or if a
            horizon's support is too narrow for the fixed tail slots.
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

    ``centres[h, k]`` is the residual centre in GCU for horizon ``h`` (H1..H4)
    and physical state code ``k`` in 0..127. Code 64 is always zero residual;
    codes below 64 hold negative centres and codes above 64 positive centres.
    ``edges[h]`` stores 129 strictly increasing decision boundaries (midpoints
    between adjacent centres, with ``-inf`` and ``+inf`` at the ends) in GCU.

    Args:
        centres (np.ndarray): Integer residual centres with shape ``[4,128]``.
    """

    centres: np.ndarray
    edges: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        """Validate centre layout and compute midpoint bin edges.

        Checks shape ``[4,128]``, strict per-horizon increase, 64 negative and
        63 positive states, zero at index 64, and presence of all fixed centres
        -16..16; then computes midpoint edges with infinite outer bounds.
        """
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
        """Construct and validate a codec from a ``[4,128]`` centre table.

        Args:
            centres (np.ndarray): Integer residual centres in GCU, shape
                ``[4,128]``.

        Returns:
            DDAHCodec: Validated codec with computed midpoint edges.

        Raises:
            EncodingError: If the centre layout is invalid.
        """
        return cls(centres=np.asarray(centres, dtype=np.int64))

    def encode_residuals(self, values: np.ndarray) -> dict:
        """Encode residuals by nearest centre and return codes and Gray bits.

        For each horizon, residual values are mapped to the nearest integer
        centre (ties choose the lower index), then to physical state codes,
        Gray bits, and reconstructed centre values. Values below/above the
        centre range are still quantized to the end centres and flagged in
        ``outside_low``/``outside_high``; they are not rejected.

        Args:
            values (np.ndarray): Residual values with shape ``[N,4]``, in GCU.

        Returns:
            dict: Keys ``codes`` int64 ``[N,4]``, ``bits`` float32 ``[N,28]``,
            ``reconstructed`` float64 ``[N,4]`` (GCU), ``outside_low`` and
            ``outside_high`` boolean masks ``[N,4]``, and ``n_outside`` total
            outside entry count.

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
            codes (np.ndarray): Physical state codes with shape ``[N,4]`` and
                values in ``0..127``.

        Returns:
            np.ndarray: Float64 residual centres with shape ``[N,4]`` in GCU.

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
        """Map 28 visible Gray bits to residual centre values.

        Args:
            bits (np.ndarray): Gray bits with shape ``[N,28]``.

        Returns:
            np.ndarray: Float64 residual centres with shape ``[N,4]`` in GCU.
        """
        return self.decode_codes(gray_bits_to_codes(bits))

    def decode_demand(self, codes: np.ndarray, anchor: float) -> np.ndarray:
        """Map physical state codes to non-negative physical demand.

        Applies ``max(0, anchor + centre)`` per horizon in GCU; the clamp is
        applied after residual decoding and does not alter model state mass.

        Args:
            codes (np.ndarray): Physical state codes with shape ``[N,4]``.
            anchor (float): Raw origin-hour demand ``Y[origin,gpu]`` in GCU.

        Returns:
            np.ndarray: Float64 demand values >= 0 with shape ``[N,4]`` in GCU.
        """
        return np.maximum(0.0, float(anchor) + self.decode_codes(codes))

    def physical_atoms(self, anchor: float) -> np.ndarray:
        """Return all 128 physical demand atoms per horizon for one anchor.

        Args:
            anchor (float): Raw origin-hour demand in GCU.

        Returns:
            np.ndarray: Float64 array with shape ``[4,128]`` in GCU, where
            ``atoms[h, k] = max(0, anchor + centres[h, k])``.
        """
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

# QAC_V1 fits fixed-knot monotone marginal maps and never introduces new atoms.
QAC_ALGORITHM_ID = "QAC_V1"
# Default ULP-scale tolerance for deciding that a float observation coincides
# with a physical atom when computing left/right PIT bounds.
PIT_COINCIDENCE_ULPS = 64
# A normalized float64 PMF with at most 128 atoms can have a partial sum
# slightly outside [0, 1] purely from summation rounding (bounded by a small
# multiple of machine epsilon, ~5.7e-14 here). Only endpoints within this
# representation tolerance are snapped; substantive out-of-range input is
# still rejected.
PIT_BOUNDARY_ATOL = 256.0 * float(np.finfo(np.float64).eps)


def validate_nodes(nodes) -> np.ndarray:
    """Validate fixed calibration CDF nodes.

    Nodes are probability levels in ``[0,1]``; at least three are required and
    the first/last must be exactly 0 and 1 for pinned endpoints.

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
    """Snap only float-rounding endpoint excursions, rejecting real outliers.

    Values within ``PIT_BOUNDARY_ATOL`` of 0 or 1 are clamped to the endpoint;
    non-finite values or values farther outside ``[0,1]`` raise
    :class:`CalibrationError`.
    """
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
    """Validate a unit-interval array, snapping only rounding-level endpoints.

    Array entries must be finite and within ``[-atol, 1+atol]``; entries just
    outside the unit interval are clamped, while larger excursions raise
    :class:`CalibrationError`.
    """
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise CalibrationError(f"{name} contains non-finite values")
    if np.any(array < -PIT_BOUNDARY_ATOL) or np.any(array > 1.0 + PIT_BOUNDARY_ATOL):
        raise CalibrationError(f"{name} falls outside [0,1]")
    snapped = np.where(array < 0.0, 0.0, array)
    return np.where(snapped > 1.0, 1.0, snapped)


def monotone_map(u, nodes, values=None) -> np.ndarray:
    """Evaluate a piecewise-linear monotone CDF map; identity if values omitted.

    Interpolates linearly between fixed knots with pinned endpoints (mapped
    value 0 at node 0 and 1 at node 1) and validates non-decreasing mapping
    values. Input CDF values are snapped only for rounding-level endpoint
    excursions.

    Args:
        u (array-like): Input CDF probabilities, snapped only for rounding-level
            endpoint excursions outside ``[0,1]``.
        nodes (array-like): Fixed increasing CDF knots from 0 to 1.
        values (array-like, optional): Mapped values at ``nodes``; identity
            map is used when omitted.

    Returns:
        np.ndarray: Mapped probabilities with the same shape as ``u``.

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

    For a discrete CDF, atoms below ``y`` (outside a ULP coincidence window)
    form the strict lower bound ``F(y-)``; atoms within the tolerance form the
    probability jump, giving upper bound ``F(y) = F(y-) + jump``. When the
    observation falls between atoms the jump is zero and both bounds equal the
    same CDF value. This interval drives randomized-PIT QAC fitting.

    Args:
        pmf (array-like): One-dimensional non-negative probability masses.
        atoms (array-like): Matching physical atom values (GCU for demand).
        y (float): Observed demand value (GCU).
        coincidence_ulps (int): ULP-scale coincidence guard for float atoms.

    Returns:
        tuple[float, float, float]: Strict lower bound ``F(y-)``, upper bound
        ``F(y)``, and non-negative probability jump at the observation.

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
    """Conditional CDF of the randomized PIT at ``u``.

    Given lower PIT bound ``f_less`` and atom probability ``jump``, returns the
    probability that the randomized PIT (uniform over the atom's probability
    interval) is <= ``u``. For a zero-width interval this is a step function at
    ``f_less``; otherwise it is clipped linear interpolation.
    """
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

    For each knot probability ``level``, evaluates the expected conditional CDF
    of the randomized PIT over all ``M`` intervals, averages over intervals to
    obtain ``raw[index]``, pins endpoints to 0 and 1, and enforces monotonicity
    by cumulative maximum. The returned map values are
    ``(1 - shrinkage) * identity + shrinkage * raw`` with endpoints pinned.
    No node or shrinkage search is performed.

    Args:
        f_less (np.ndarray): PIT lower bounds with shape ``[M]`` in ``[0,1]``.
        jump (np.ndarray): PIT probability jumps with shape ``[M]`` >= 0.
        nodes (array-like): Fixed increasing CDF knots from 0 to 1.
        shrinkage (float): Shrinkage weight in ``[0,1]`` toward identity.
        min_fit_pits (int): Minimum required number ``M`` of fitted intervals.

    Returns:
        dict: Fitted ``nodes``, ``raw_values``, shrunk ``values``, shrinkage,
        ``n_fit_pits``, endpoint/monotonicity diagnostics, and algorithm id
        ``QAC_V1``.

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
    """Fit deterministic PITs (zero jump) for a compact calibration check.

    Convenience wrapper around :func:`fit_raw_map` with zero-width PIT
    intervals; valid deterministic PIT values must lie in ``[0,1]``.
    """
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

    Maps cumulative probabilities at atom boundaries through the piecewise
    linear CDF map and assigns each atom the mapped CDF increment
    ``F_mapped(F_i) - F_mapped(F_{i-1})``. No new atoms are introduced, total
    mass error is checked against ``mass_atol`` and the final atom absorbs
    roundoff-level residual mass to sum exactly to one.

    Args:
        pmf (array-like): Input probability masses over ``atoms``.
        atoms (array-like): Matching physical atom values (GCU for demand).
        nodes (array-like): Fixed CDF knots from 0 to 1.
        values (array-like, optional): Mapping values at ``nodes``; identity
            map is used when omitted.
        mass_atol (float): Allowed mass-conservation error before correction.

    Returns:
        tuple[np.ndarray, np.ndarray, dict]: Ascending unique atoms, calibrated
        masses (same length), and diagnostics (support preserved, mass,
        monotone/endpoint checks).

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

    Computes one discrete PIT interval per supplied PMF/observation pair,
    validates the minimum count and configuration constraints, then fits the
    fixed-knot shrunk monotone map with :func:`fit_raw_map`. Each Fit origin
    normally contributes one PMF/observation per horizon.

    Args:
        pmfs_and_atoms (sequence[tuple[np.ndarray, np.ndarray]]): Pairs of
            physical atoms (GCU) and probability masses used for fitting.
        y_values (sequence[float]): Matching observed demand values (GCU).
        config (CalibrationConfig, optional): Calibration settings; defaults
            to fixed QAC_V1 nodes, shrinkage 0.5, and minimum PIT count 1,000.

    Returns:
        dict: Fitted map values and diagnostic metadata (algorithm id,
        ``n_fit_pits``, monotone/endpoint flags).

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
    """Return the midpoint of the calibrated PIT for diagnostics.

    Calibrates the PMF with the supplied map (identity if ``values`` is
    omitted), recomputes its PIT interval at ``y``, and returns the midpoint;
    useful for monitoring calibration drift without changing mass support.
    """
    grid = (
        np.asarray(nodes, dtype=np.float64)
        if nodes is not None
        else CalibrationConfig().nodes
    )
    unique_atoms, calibrated, _ = calibrate_pmf(pmf, atoms, grid, values)
    lo, hi, _ = pit_interval(calibrated, unique_atoms, y)
    return float(lo + 0.5 * (hi - lo))
