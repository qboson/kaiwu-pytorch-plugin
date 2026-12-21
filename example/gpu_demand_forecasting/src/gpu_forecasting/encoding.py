"""Residual state encoding: DDA-H discrete codec and reflected Gray bit mapping.

This module implements mathematical encoding/decoding only and does not access any
data files. Frozen semantics:

* Each Origin forecasts 4 horizons (H1..H4); each horizon represents its residual
  with a 128-state DDA-H (discrete demand-aware, horizon-specific) set of integer
  centres;
* Each horizon uses 7 visible bits, interpreted as a little-endian Gray integer;
* Physical state code ``k`` and Gray integer ``g`` satisfy ``g = k ^ (k >> 1)``;
* Physical state 64 is exactly the zero-residual state, states 0..63 are negative
  and states 65..127 are positive;
* A physical residual decodes to ``max(0, anchor + centre)``. The anchor is the
  historical GPU demand at the Origin hour: the frozen Train path uses the
  inverse of the last-frame float32 standardized demand, while
  Validation/Fit/Assessment/Test use raw ``Y[origin, gpu]``. The clamp occurs
  only in the physical demand domain and does not change the model's internal
  128-state probability mass.

The construction rule follows the frozen Train-only greedy algorithm: fixed central
interval -16..16, fixed tail endpoints determined jointly by the Train residuals and
the historical support range, and remaining states filled by marginal gain.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

HORIZONS = 4
BITS_PER_HORIZON = 7
STATES_PER_HORIZON = 128
ZERO_STATE = 64
NEGATIVE_STATES = 64
POSITIVE_STATES = 63
CENTRAL_NEGATIVE = tuple(range(-16, 0))
CENTRAL_POSITIVE = tuple(range(1, 17))
CENTRAL_INTEGERS = tuple(range(-16, 17))


class EncodingError(RuntimeError):
    """Encoding, decoding or DDA-H construction failure."""


def physical_to_gray_table() -> np.ndarray:
    """Return the 7-bit reflected Gray mapping table: physical state code -> Gray integer."""
    k = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return k ^ (k >> 1)


def gray_to_physical_table() -> np.ndarray:
    """Inverse mapping table: Gray integer -> physical state code."""
    table = physical_to_gray_table()
    inverse = np.empty_like(table)
    inverse[table] = np.arange(STATES_PER_HORIZON, dtype=np.int64)
    return inverse


def gray_inverse_xor(g: np.ndarray) -> np.ndarray:
    """Invert the 7-bit reflected Gray code with successive XORs to cross-check the table."""
    b = np.asarray(g, dtype=np.int64).copy()
    if np.any(b < 0) or np.any(b >= STATES_PER_HORIZON):
        raise EncodingError("Gray integer out of range 0..127")
    for shift in (1, 2, 4, 8, 16, 32):
        b ^= b >> shift
    return b & (STATES_PER_HORIZON - 1)


def physical_to_gray(k: np.ndarray) -> np.ndarray:
    """Map physical state codes to Gray integers."""
    idx = np.asarray(k, dtype=np.int64)
    if np.any(idx < 0) or np.any(idx >= STATES_PER_HORIZON):
        raise EncodingError("Physical state code out of range 0..127")
    return physical_to_gray_table()[idx]


def gray_to_physical(g: np.ndarray) -> np.ndarray:
    """Map Gray integers to physical state codes."""
    idx = np.asarray(g, dtype=np.int64)
    if np.any(idx < 0) or np.any(idx >= STATES_PER_HORIZON):
        raise EncodingError("Gray integer out of range 0..127")
    return gray_to_physical_table()[idx]


def integers_to_bits(values: np.ndarray, bits: int = BITS_PER_HORIZON) -> np.ndarray:
    """Expand integers along the trailing dimension into little-endian bits, shape ``[..., bits]``."""
    v = np.asarray(values, dtype=np.int64)
    shifts = np.arange(bits, dtype=np.int64)
    out = ((v[..., None] >> shifts) & 1).astype(np.float32)
    return out


def bits_to_integers(bits: np.ndarray, bits_per_value: int = BITS_PER_HORIZON) -> np.ndarray:
    """Fold little-endian bits into integers."""
    b = np.asarray(bits, dtype=np.int64)
    if b.shape[-1] % bits_per_value != 0:
        raise EncodingError(f"bit dimension is not divisible by {bits_per_value}")
    shape = b.shape[:-1] + (b.shape[-1] // bits_per_value, bits_per_value)
    v = b.reshape(shape)
    shifts = np.arange(bits_per_value, dtype=np.int64)
    return (v * (1 << shifts)).sum(axis=-1)


def codes_to_gray_bits(codes: np.ndarray) -> np.ndarray:
    """Map 4 physical state codes to 28 visible Gray bits."""
    c = np.asarray(codes, dtype=np.int64)
    if c.ndim != 2 or c.shape[1] != HORIZONS:
        raise EncodingError(f"codes shape must be [N,{HORIZONS}], got {c.shape}")
    bits = integers_to_bits(physical_to_gray(c))
    return bits.reshape(c.shape[0], HORIZONS * BITS_PER_HORIZON).astype(np.float32)


def gray_bits_to_codes(bits: np.ndarray, n_horizons: int = HORIZONS) -> np.ndarray:
    """Map 28 visible Gray bits to 4 physical state codes."""
    b = np.asarray(bits, dtype=np.int64)
    if b.ndim != 2 or b.shape[1] != n_horizons * BITS_PER_HORIZON:
        raise EncodingError(
            f"bits shape must be [N,{n_horizons * BITS_PER_HORIZON}], got {b.shape}"
        )
    gray = bits_to_integers(b)
    return gray_to_physical(gray)


def gather_physical_from_gray_pmf(raw_gray: np.ndarray) -> np.ndarray:
    """Reorder a Gray-integer-indexed probability mass table into physical state code order.

    ``raw_gray[..., g]`` is the probability of Gray integer ``g``; the returned
    array satisfies ``out[..., k] = raw_gray[..., gray(k)]``. This only
    rearranges mass and does not change it.
    """
    r = np.asarray(raw_gray, dtype=np.float64)
    if r.shape[-1] != STATES_PER_HORIZON:
        raise EncodingError(f"Gray PMF trailing dimension must be {STATES_PER_HORIZON}")
    return np.take(r, physical_to_gray_table(), axis=-1)


def physical_atoms(anchor: float, centres: np.ndarray) -> np.ndarray:
    """Decode physical residual centres into demand values, preserving duplicate atoms."""
    a = np.asarray(centres, dtype=np.float64)
    return np.maximum(0.0, float(anchor) + a)


def _lex_choice(
    candidates: np.ndarray,
    gain: np.ndarray,
    min_dist: np.ndarray,
    available: np.ndarray,
) -> int:
    """Frozen ordering: largest gain, largest minimum spacing, smallest absolute value, then ascending integer."""
    idx = np.flatnonzero(available)
    if idx.size == 0:
        raise EncodingError("Greedy construction has no available candidate")
    z = candidates[idx]
    keys = (z, np.abs(z), -min_dist[idx], -gain[idx])
    order = np.lexsort(keys)
    return int(idx[order[0]])


def _greedy_side(
    residual_side: np.ndarray,
    *,
    horizon: int,
    side: str,
    fixed_centres: list[int],
    candidate_range: tuple[int, int],
    slots: int,
) -> list[int]:
    """Deterministic one-sided greedy construction; each slot selects the integer centre with the largest coverage gain."""
    r = np.asarray(residual_side, dtype=np.float64)
    if r.size == 0:
        raise EncodingError(f"H{horizon + 1} {side} side has no Train residuals")
    if side == "negative" and not np.all(r < 0.0):
        raise EncodingError("Negative side received nonnegative residuals")
    if side == "positive" and not np.all(r > 0.0):
        raise EncodingError("Positive side received nonpositive residuals")

    lo, hi = candidate_range
    candidates = np.arange(lo, hi + 1, dtype=np.int64)
    fixed = np.asarray(fixed_centres, dtype=np.float64)
    centres = [int(x) for x in fixed_centres]
    dist = np.min(np.abs(r[:, None] - fixed[None, :]), axis=1)
    available = np.ones(candidates.size, dtype=bool)

    for _ in range(int(slots)):
        diff = np.abs(r[:, None] - candidates[None, :])
        improvement = np.maximum(0.0, dist[:, None] - diff)
        gain = improvement.sum(axis=0)
        min_dist = np.min(
            np.abs(candidates[:, None] - np.asarray(centres, dtype=np.float64)[None, :]),
            axis=1,
        )
        pick = _lex_choice(candidates, gain, min_dist, available)
        centre = int(candidates[pick])
        centres.append(centre)
        available[pick] = False
        dist = np.minimum(dist, np.abs(r - float(centre)))
    return centres


def _endpoint(residual_h: np.ndarray, old_centres: np.ndarray | None) -> tuple[int, int]:
    """Fixed tail endpoints: round Train extrema outward and take the union with the historical support range."""
    r = np.asarray(residual_h, dtype=np.float64)
    if r.size == 0 or not np.all(np.isfinite(r)):
        raise EncodingError("Train residuals are empty or contain non-finite values")
    train_min = float(np.min(r))
    train_max = float(np.max(r))
    if old_centres is None:
        old_lo, old_hi = train_min, train_max
    else:
        old = np.sort(np.asarray(old_centres, dtype=np.float64))
        old_lo, old_hi = float(old[0]), float(old[-1])
    neg = int(np.floor(min(train_min, old_lo)))
    pos = int(np.ceil(max(train_max, old_hi)))
    if neg > -16 or pos < 16:
        raise EncodingError(
            f"Fixed centres -16..16 are incompatible with endpoints: negative={neg}, positive={pos}"
        )
    return neg, pos


def construct_ddah(
    train_residuals: np.ndarray,
    *,
    old_centres: np.ndarray | None = None,
) -> "DDAHCodec":
    """Construct DDA-H state centres for the 4 horizons from Train residuals.

    Parameters
    ----------
    train_residuals:
        Train residuals with shape ``[N, 4]`` ordered H1..H4.
    old_centres:
        Optional historical shared encoding centres ``[4,128]``; used only to
        extend tail endpoints to the historical support range. If ``None``,
        tail endpoints are determined only by the Train extrema.
    """
    r = np.asarray(train_residuals, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] != HORIZONS:
        raise EncodingError(f"Train residuals shape must be [N,{HORIZONS}], got {r.shape}")
    if not np.all(np.isfinite(r)):
        raise EncodingError("Train residuals contain non-finite values")
    if old_centres is not None:
        old = np.asarray(old_centres, dtype=np.float64)
        if old.shape != (HORIZONS, STATES_PER_HORIZON):
            raise EncodingError(f"old_centres shape must be [{HORIZONS},{STATES_PER_HORIZON}]")

    centre_rows = []
    for h in range(HORIZONS):
        old_row = None if old_centres is None else old[h]
        neg_ep, pos_ep = _endpoint(r[:, h], old_row)
        neg_fixed = [neg_ep] + list(CENTRAL_NEGATIVE) + [0]
        pos_fixed = [0] + list(CENTRAL_POSITIVE) + [pos_ep]
        neg_slots = NEGATIVE_STATES - len(CENTRAL_NEGATIVE) - 1  # 47
        pos_slots = POSITIVE_STATES - len(CENTRAL_POSITIVE) - 1  # 46
        neg_selected = _greedy_side(
            r[r[:, h] < 0.0, h],
            horizon=h,
            side="negative",
            fixed_centres=neg_fixed,
            candidate_range=(neg_ep + 1, -17),
            slots=neg_slots,
        )
        pos_selected = _greedy_side(
            r[r[:, h] > 0.0, h],
            horizon=h,
            side="positive",
            fixed_centres=pos_fixed,
            candidate_range=(17, pos_ep - 1),
            slots=pos_slots,
        )
        negative = sorted(int(x) for x in neg_selected if x < 0)
        positive = sorted(int(x) for x in pos_selected if x > 0)
        if len(negative) != NEGATIVE_STATES or len(positive) != POSITIVE_STATES:
            raise EncodingError(f"H{h + 1} centre count does not match the frozen layout")
        centres_h = np.asarray(negative + [0] + positive, dtype=np.int64)
        centre_rows.append(centres_h)
    return DDAHCodec.from_centres(np.stack(centre_rows, axis=0))


@dataclass
class DDAHCodec:
    """DDA-H codec with 4 horizons and 128 integer centres per horizon.

    ``centres`` has shape ``[4,128]``. ``edges`` has shape ``[4,129]``: bucket
    boundaries midway between adjacent centres, with ``-inf`` and ``+inf`` at
    the two ends.
    """

    centres: np.ndarray
    edges: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        c = np.asarray(self.centres, dtype=np.int64)
        if c.shape != (HORIZONS, STATES_PER_HORIZON):
            raise EncodingError(f"centres shape must be [{HORIZONS},{STATES_PER_HORIZON}]")
        if np.any(~np.isfinite(c)):
            raise EncodingError("centres contain non-finite values")
        for h in range(HORIZONS):
            if not np.all(np.diff(c[h]) > 0):
                raise EncodingError(f"H{h + 1} centres are not strictly increasing")
            if int(np.sum(c[h] < 0)) != NEGATIVE_STATES:
                raise EncodingError(f"H{h + 1} negative state count is wrong")
            if int(np.sum(c[h] > 0)) != POSITIVE_STATES:
                raise EncodingError(f"H{h + 1} positive state count is wrong")
            if int(c[h, ZERO_STATE]) != 0:
                raise EncodingError(f"H{h + 1} zero state is not 0")
            if not np.all(np.isin(np.arange(-16, 17), c[h])):
                raise EncodingError(f"H{h + 1} is missing fixed centres -16..16")
        self.centres = c
        internal = (c[:, :-1].astype(np.float64) + c[:, 1:].astype(np.float64)) / 2.0
        edges = np.empty((HORIZONS, STATES_PER_HORIZON + 1), dtype=np.float64)
        edges[:, 0] = -np.inf
        edges[:, 1:-1] = internal
        edges[:, -1] = np.inf
        self.edges = edges

    @classmethod
    def from_centres(cls, centres: np.ndarray) -> "DDAHCodec":
        return cls(centres=np.asarray(centres, dtype=np.int64))

    def encode_residuals(self, values: np.ndarray) -> dict:
        """Nearest-centre encoding; returns codes, bits, reconstructed values and out-of-range flags."""
        v = np.asarray(values, dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != HORIZONS:
            raise EncodingError(f"Encoding input shape must be [N,{HORIZONS}]")
        if not np.all(np.isfinite(v)):
            raise EncodingError("Encoding input contains non-finite values")
        codes = np.empty(v.shape, dtype=np.int64)
        outside_low = np.zeros(v.shape, dtype=bool)
        outside_high = np.zeros(v.shape, dtype=bool)
        for h in range(HORIZONS):
            c = self.centres[h].astype(np.float64)
            idx = np.searchsorted(c, v[:, h], side="left")
            lo = np.clip(idx - 1, 0, STATES_PER_HORIZON - 1)
            hi = np.clip(idx, 0, STATES_PER_HORIZON - 1)
            dlo = np.abs(v[:, h] - c[lo])
            dhi = np.abs(v[:, h] - c[hi])
            codes[:, h] = np.where(dlo <= dhi, lo, hi)
            outside_low[:, h] = v[:, h] < c[0]
            outside_high[:, h] = v[:, h] > c[-1]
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
        c = np.asarray(codes)
        if c.ndim != 2 or c.shape[1] != HORIZONS:
            raise EncodingError(f"codes shape must be [N,{HORIZONS}]")
        c = c.astype(np.int64)
        if np.any((c < 0) | (c >= STATES_PER_HORIZON)):
            raise EncodingError("Physical state code out of range 0..127")
        return np.stack([self.centres[h][c[:, h]] for h in range(HORIZONS)], axis=1).astype(np.float64)

    def decode_bits(self, bits: np.ndarray) -> np.ndarray:
        """Map 28 Gray bits to residual centre values."""
        return self.decode_codes(gray_bits_to_codes(bits))

    def decode_demand(self, codes: np.ndarray, anchor: float) -> np.ndarray:
        """Map physical state codes to non-negative GPU demand ``max(0, anchor + centre)``."""
        return np.maximum(0.0, float(anchor) + self.decode_codes(codes))

    def identity(self) -> dict:
        """Stable codec identity; used to match frozen assets and checkpoints."""
        c = np.ascontiguousarray(self.centres, dtype=np.int64)
        return {
            "codec_id": "DDA_H_V1",
            "n_states": STATES_PER_HORIZON,
            "bits_per_horizon": BITS_PER_HORIZON,
            "bit_order": "little_endian",
            "zero_state_index": ZERO_STATE,
            "centres_sha256": hashlib.sha256(c.tobytes(order="C")).hexdigest(),
            "support_lo": self.centres[:, 0].tolist(),
            "support_hi": self.centres[:, -1].tolist(),
        }

    def to_dict(self) -> dict:
        return {"centres": self.centres.tolist(), **self.identity()}

    @classmethod
    def from_dict(cls, payload: dict) -> "DDAHCodec":
        """Construct from a JSON view; verify identity if ``centres_sha256`` is present."""
        centres = np.asarray(payload["centres"], dtype=np.int64)
        expected = payload.get("centres_sha256")
        actual = hashlib.sha256(
            np.ascontiguousarray(centres, dtype=np.int64).tobytes(order="C")
        ).hexdigest()
        if expected is not None and str(expected) != actual:
            raise EncodingError(
                f"DDA-H centres SHA256 mismatch: file {expected}, computed {actual}"
            )
        return cls.from_centres(centres)

    @classmethod
    def load_npz(cls, path, *, expected_centres_sha256: str | None = None) -> "DDAHCodec":
        """Read the authoritative frozen ``DDA_H_V1.npz``.

        The deliverable provides both a compact JSON view and the authoritative
        NPZ; the customer implementation must read the authoritative NPZ
        directly rather than requiring manual conversion. ``centres`` in the NPZ
        is ``int64 [4,128]``, matching this class's internal representation.
        """
        from pathlib import Path as _Path

        p = _Path(path)
        with np.load(p, allow_pickle=False) as z:
            if "centres" not in z.files:
                raise EncodingError(f"{p} is missing centres")
            centres = np.asarray(z["centres"], dtype=np.int64)
        actual = hashlib.sha256(
            np.ascontiguousarray(centres, dtype=np.int64).tobytes(order="C")
        ).hexdigest()
        if expected_centres_sha256 is not None and str(expected_centres_sha256) != actual:
            raise EncodingError(
                f"Authoritative NPZ centres SHA256 mismatch: expected {expected_centres_sha256}, computed {actual}"
            )
        return cls.from_centres(centres)

    def save(self, path) -> None:
        from pathlib import Path

        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "DDAHCodec":
        from pathlib import Path

        p = Path(path)
        if p.suffix == ".npz":
            return cls.load_npz(p)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def verify_gray_mapping() -> dict:
    """Independent consistency check for offline tests and delivery verification."""
    table = physical_to_gray_table()
    inverse = gray_to_physical_table()
    checks = {
        "bijection": bool(np.array_equal(np.sort(table), np.arange(STATES_PER_HORIZON))),
        "inverse_roundtrip": bool(np.array_equal(inverse[table], np.arange(STATES_PER_HORIZON))),
        "xor_roundtrip": bool(np.array_equal(gray_inverse_xor(table), np.arange(STATES_PER_HORIZON))),
        "zero_physical_64_maps_to_gray_96": bool(table[ZERO_STATE] == 96),
        "central_63_64_65": [int(table[63]), int(table[64]), int(table[65])],
        "all_pass": True,
    }
    checks["all_pass"] = bool(
        checks["bijection"]
        and checks["inverse_roundtrip"]
        and checks["xor_roundtrip"]
        and checks["zero_physical_64_maps_to_gray_96"]
        and checks["central_63_64_65"] == [32, 96, 97]
    )
    return checks
