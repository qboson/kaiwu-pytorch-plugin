"""DDA-H residual codec and reflected Gray-bit mapping.

Each forecast origin has four horizons and each horizon uses a seven-bit
reflected Gray word for one of 128 physical residual states. State 64 is the
zero-residual state; states 0..63 are negative and 65..127 are positive.
Physical demand is ``max(0, anchor + centre)``; the clamp happens only after
decoding and can merge distinct states onto the same physical atom.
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
)

CENTRAL_NEGATIVE: Tuple[int, ...] = tuple(range(-FIXED_CENTER_RADIUS, 0))
CENTRAL_POSITIVE: Tuple[int, ...] = tuple(range(1, FIXED_CENTER_RADIUS + 1))

# The greedy constructor needs enough candidate integer centres on each side.
NEGATIVE_SLOTS: int = NEGATIVE_STATES - len(CENTRAL_NEGATIVE) - 1
POSITIVE_SLOTS: int = POSITIVE_STATES - len(CENTRAL_POSITIVE) - 1
MIN_NEGATIVE_ENDPOINT: int = -18 - NEGATIVE_SLOTS
MAX_POSITIVE_ENDPOINT: int = 18 + POSITIVE_SLOTS


class EncodingError(RuntimeError):
    """Invalid DDA-H codec, residual or Gray-bit input."""


def physical_to_gray_table() -> np.ndarray:
    """Return the seven-bit reflected Gray table: physical code -> Gray integer."""
    k = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return k ^ (k >> 1)


def gray_to_physical_table() -> np.ndarray:
    """Return the inverse Gray table: Gray integer -> physical code."""
    table = physical_to_gray_table()
    inverse = np.empty_like(table)
    inverse[table] = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return inverse


def gray_inverse_xor(g: np.ndarray) -> np.ndarray:
    """Invert the reflected Gray code by successive XOR shifts."""
    bits = np.asarray(g, dtype=np.int64).copy()
    if np.any(bits < 0) or np.any(bits >= STATES_PER_HORIZON):
        raise EncodingError("Gray integer out of range 0..127")
    for shift in (1, 2, 4, 8, 16, 32):
        bits ^= bits >> shift
    return bits & (STATES_PER_HORIZON - 1)


def physical_to_gray(k: np.ndarray) -> np.ndarray:
    """Map physical state codes to Gray integers."""
    values = np.asarray(k, dtype=np.int64)
    if np.any(values < 0) or np.any(values >= STATES_PER_HORIZON):
        raise EncodingError("Physical state code out of range 0..127")
    return physical_to_gray_table()[values]


def gray_to_physical(g: np.ndarray) -> np.ndarray:
    """Map Gray integers to physical state codes."""
    values = np.asarray(g, dtype=np.int64)
    if np.any(values < 0) or np.any(values >= STATES_PER_HORIZON):
        raise EncodingError("Gray integer out of range 0..127")
    return gray_to_physical_table()[values]


def integers_to_bits(values: np.ndarray, bits: int = BITS_PER_HORIZON) -> np.ndarray:
    """Expand integers into little-endian bits along a trailing dimension."""
    array = np.asarray(values, dtype=np.int64)
    shifts = np.arange(bits, dtype=np.int64)
    return ((array[..., None] >> shifts) & 1).astype(np.float32)


def _validated_binary_bits(bits: np.ndarray) -> np.ndarray:
    """Validate binary values before any integer conversion."""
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
    """Fold validated little-endian binary bits into integers."""
    if int(bits_per_value) < 1:
        raise EncodingError("bits_per_value must be positive")
    raw = np.asarray(bits)
    if raw.ndim < 1:
        raise EncodingError("bits must have at least one dimension")
    if raw.shape[-1] % int(bits_per_value) != 0:
        raise EncodingError("Bit dimension is not divisible by bits_per_value")
    array = _validated_binary_bits(raw)
    shape = array.shape[:-1] + (array.shape[-1] // int(bits_per_value), int(bits_per_value))
    grouped = array.reshape(shape)
    shifts = np.arange(int(bits_per_value), dtype=np.int64)
    return (grouped * (1 << shifts)).sum(axis=-1)


def codes_to_gray_bits(codes: np.ndarray) -> np.ndarray:
    """Map physical state codes ``[N,4]`` to 28 visible Gray bits."""
    array = np.asarray(codes, dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != HORIZONS:
        raise EncodingError(f"codes shape must be [N,{HORIZONS}], got {array.shape}")
    bits = integers_to_bits(physical_to_gray(array))
    return bits.reshape(array.shape[0], HORIZONS * BITS_PER_HORIZON).astype(
        np.float32
    )


def gray_bits_to_codes(bits: np.ndarray, n_horizons: int = HORIZONS) -> np.ndarray:
    """Map 28 visible Gray bits ``[N,28]`` to physical state codes ``[N,4]``."""
    raw = np.asarray(bits)
    expected = int(n_horizons) * BITS_PER_HORIZON
    if raw.ndim != 2 or raw.shape[1] != expected:
        raise EncodingError(f"bits shape must be [N,{expected}], got {raw.shape}")
    array = _validated_binary_bits(raw)
    gray = bits_to_integers(array)
    return gray_to_physical(gray)


def physical_atoms_from_centres(anchor: float, centres: np.ndarray) -> np.ndarray:
    """Decode residual centres to non-negative physical demand values."""
    values = np.asarray(centres, dtype=np.float64)
    return np.maximum(0.0, float(anchor) + values)


def _lex_choice(
    candidates: np.ndarray,
    gain: np.ndarray,
    min_dist: np.ndarray,
    available: np.ndarray,
) -> int:
    """Largest coverage gain, then spacing, smaller magnitude, lower integer."""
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
    """Outward-rounded training extrema that can hold all fixed tail states."""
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
    """Construct the 4x128 DDA-H codec from training residuals only.

    Parameters
    ----------
    train_residuals:
        Train residuals with shape ``[N, 4]`` ordered H1..H4.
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
    """Discrete demand-aware horizon codec with 128 integer centres per horizon."""

    centres: np.ndarray
    edges: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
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
        internal = (values[:, :-1].astype(np.float64) + values[:, 1:].astype(np.float64)) / 2.0
        edges = np.empty((HORIZONS, STATES_PER_HORIZON + 1), dtype=np.float64)
        edges[:, 0] = -np.inf
        edges[:, 1:-1] = internal
        edges[:, -1] = np.inf
        self.edges = edges

    @classmethod
    def from_centres(cls, centres: np.ndarray) -> "DDAHCodec":
        """Construct a codec from a ``[4,128]`` centre table."""
        return cls(centres=np.asarray(centres, dtype=np.int64))

    def encode_residuals(self, values: np.ndarray) -> dict:
        """Encode residuals by nearest centre; return codes, Gray bits and metadata."""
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
        """Map physical state codes to residual centre values."""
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
        """Map physical state codes to non-negative demand ``max(0, anchor+centre)``."""
        return np.maximum(0.0, float(anchor) + self.decode_codes(codes))

    def physical_atoms(self, anchor: float) -> np.ndarray:
        """Return all physical demand atoms ``[4,128]`` for one origin anchor."""
        return np.stack(
            [physical_atoms_from_centres(anchor, self.centres[h]) for h in range(HORIZONS)],
            axis=0,
        )
