"""QAC_V1: fixed-knot monotone quantile calibration of discrete DDA-H distributions.

Frozen design:

* All GPUs share one knot set ``(0, .01, .05, .10, .25, .50, .75, .90,
  .95, .99, 1)``;
* Each GPU pools its four horizons in one fit; there is no per-horizon map;
* The shrinkage coefficient is fixed at 0.50 and is not searched;
* A monotone piecewise-linear CDF map with pinned endpoints ``T(0)=0``, ``T(1)=1``;
* Only mass on existing physical atoms is redistributed; no new support is added;
* Randomized PIT against discrete atoms uses analytic integration, not Monte Carlo.

For an observation ``y``, the randomized PIT is uniform on the atom's probability
jump ``(F(y-), F(y)]`` when ``y`` coincides with an atom; ``pit_interval`` returns
this jump. A tiny ULP-scale coincidence guard absorbs float64 roundoff between
decode and label paths without masking genuine non-atom grid positions.
QAC calibrates marginal distributions only. It does not define a joint distribution
and is not combined with Copula.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import aggregate_duplicate_atoms

QAC_ALGORITHM_ID = "QAC_V1"
QAC_NODES = (0.00, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.00)
QAC_SHRINKAGE = 0.50
QAC_MINIMUM_FIT_PITS = 1000
QAC_MASS_ATOL = 1e-12
# ULP-scale guard used only to recognize a mathematically coincident atom and
# observation whose float64 decoding/label paths differ by roundoff.  It is
# deliberately many orders of magnitude below any real residual-grid spacing
# and is *not* a substitute for consistent anchor semantics.
PIT_COINCIDENCE_ULPS = 64


class CalibrationError(RuntimeError):
    """QAC node, PIT or probability-mass error."""


@dataclass(frozen=True)
class QACConfig:
    nodes: tuple[float, ...] = QAC_NODES
    shrinkage: float = QAC_SHRINKAGE
    minimum_fit_pits: int = QAC_MINIMUM_FIT_PITS
    mass_atol: float = QAC_MASS_ATOL


def validate_nodes(nodes=QAC_NODES) -> np.ndarray:
    u = np.asarray(nodes, dtype=np.float64)
    if u.ndim != 1 or u.size < 3:
        raise CalibrationError("nodes must be 1D with at least 3 entries")
    if not np.all(np.isfinite(u)):
        raise CalibrationError("nodes contain non-finite values")
    if u[0] != 0.0 or u[-1] != 1.0:
        raise CalibrationError("node endpoints must be 0 and 1")
    if np.any(np.diff(u) <= 0.0):
        raise CalibrationError("nodes must be strictly increasing")
    return u


def monotone_map(u, nodes=QAC_NODES, values=None) -> np.ndarray:
    """Piecewise-linear monotone map; identity when ``values=None``."""
    x = np.asarray(u, dtype=np.float64)
    un = validate_nodes(nodes)
    v = un.copy() if values is None else np.asarray(values, dtype=np.float64)
    if v.shape != un.shape:
        raise CalibrationError("nodes and mapping values have different shapes")
    if not np.all(np.isfinite(v)):
        raise CalibrationError("mapping values contain non-finite values")
    if v[0] != 0.0 or v[-1] != 1.0:
        raise CalibrationError("mapping endpoints must be fixed at 0 and 1")
    if np.any(np.diff(v) < 0.0):
        raise CalibrationError("mapping is not monotone")
    return np.interp(np.clip(x, 0.0, 1.0), un, v)


def pit_interval(
    pmf, atoms, y: float, *, coincidence_ulps: int = PIT_COINCIDENCE_ULPS
) -> tuple[float, float, float]:
    """Return the discrete PIT tuple ``(F(y-), F(y), jump)``.

    The mathematical definition strictly uses ``a < y`` and ``a <= y``. To avoid
    classifying a true atom as strictly below the observation because two
    mathematically equal float64 computation paths (for example, the same anchor
    plus an integer residual centre vs. the raw label) differ by 1--2 ULPs of
    roundoff, atoms nearly coincident with the observation within a ULP-scale band
    of the same magnitude are treated as equal: ``f_less`` counts only atoms
    strictly below the coincidence band, and ``f_le`` counts atoms in the band
    and below, so their difference is that atom's mass. A genuine non-atom grid
    position (spacing much larger than this scale) still yields zero jump.
    """
    a, p = aggregate_duplicate_atoms(pmf, atoms)
    yf = float(y)
    if not np.isfinite(yf):
        raise CalibrationError("observation is non-finite")
    ulps = int(coincidence_ulps)
    if ulps < 0:
        raise CalibrationError("coincidence_ulps must be non-negative")
    if a.size:
        scale = max(1.0, abs(yf), float(np.max(np.abs(a))))
    else:
        scale = max(1.0, abs(yf))
    tol = 0.0 if ulps == 0 else float(ulps) * float(np.spacing(scale))
    f_less = float(np.sum(p[a < yf - tol]))
    f_le = float(np.sum(p[a <= yf + tol]))
    return f_less, f_le, float(f_le - f_less)


def analytic_pit_cdf(f_less: float, jump: float, u: float) -> float:
    """Conditional CDF of the randomized PIT, ``P(U <= u | y)``."""
    if jump <= 0.0:
        return 1.0 if float(u) >= float(f_less) else 0.0
    return float(np.clip((float(u) - float(f_less)) / float(jump), 0.0, 1.0))


def fit_raw_map(
    f_less: np.ndarray,
    jump: np.ndarray,
    nodes=QAC_NODES,
    *,
    shrinkage: float = QAC_SHRINKAGE,
    minimum_fit_pits: int = QAC_MINIMUM_FIT_PITS,
) -> dict:
    """Fixed-knot empirical map of the analytic randomized PIT.

    Raw knot values are the mean conditional probabilities over pooled Fit
    observations; the raw map is then made monotone and shrunk toward the
    identity map with fixed shrinkage 0.50. There is no node search, no
    shrinkage search and no per-horizon map.
    """
    un = validate_nodes(nodes)
    fl = np.asarray(f_less, dtype=np.float64)
    jp = np.asarray(jump, dtype=np.float64)
    if fl.shape != jp.shape or fl.ndim != 1:
        raise CalibrationError("PIT interval shapes do not match")
    if np.any(~np.isfinite(fl)) or np.any(~np.isfinite(jp)):
        raise CalibrationError("PIT intervals contain non-finite values")
    if np.any(fl < 0.0) or np.any(fl > 1.0) or np.any(jp < 0.0) or np.any(fl + jp > 1.0 + 1e-12):
        raise CalibrationError("PIT intervals fall outside [0,1]")
    if fl.size < int(minimum_fit_pits):
        raise CalibrationError(f"Fit PIT count {fl.size} is below the minimum {minimum_fit_pits}")
    if not 0.0 <= float(shrinkage) <= 1.0:
        raise CalibrationError("shrinkage must lie in [0,1]")
    raw = np.empty(un.size, dtype=np.float64)
    with_jump = jp > 0.0
    for j, u in enumerate(un):
        vals = np.zeros(fl.size, dtype=np.float64)
        vals[with_jump] = np.clip((u - fl[with_jump]) / jp[with_jump], 0.0, 1.0)
        vals[~with_jump] = (u >= fl[~with_jump]).astype(np.float64)
        raw[j] = float(np.mean(vals))
    raw[0], raw[-1] = 0.0, 1.0
    raw = np.maximum.accumulate(raw)
    values = (1.0 - float(shrinkage)) * un + float(shrinkage) * raw
    values[0], values[-1] = 0.0, 1.0
    if np.any(np.diff(values) < 0.0):
        raise CalibrationError("shrunk map is not monotone")
    return {
        "algorithm_id": QAC_ALGORITHM_ID,
        "nodes": [float(x) for x in un],
        "n_nodes": int(un.size),
        "n_free_parameters": int(un.size - 2),
        "raw_values": [float(x) for x in raw],
        "values": [float(x) for x in values],
        "shrinkage": float(shrinkage),
        "n_fit_pits": int(fl.size),
        "pooled_horizons": 4,
        "per_horizon_maps": 0,
        "node_search_performed": False,
        "shrinkage_search_performed": False,
        "analytical_randomized_pit": True,
        "monte_carlo_used": False,
        "endpoints_pinned": True,
        "monotone": True,
    }


def fit_map_from_pits(
    pits: np.ndarray,
    nodes=QAC_NODES,
    *,
    shrinkage: float = QAC_SHRINKAGE,
    minimum_fit_pits: int = QAC_MINIMUM_FIT_PITS,
) -> dict:
    """Convenience fit for deterministic PITs (jump treated as 0)."""
    u = np.asarray(pits, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(u)) or np.any((u < 0.0) | (u > 1.0)):
        raise CalibrationError("invalid deterministic PIT")
    return fit_raw_map(
        u, np.zeros_like(u), nodes, shrinkage=shrinkage, minimum_fit_pits=minimum_fit_pits
    )


def calibrate_pmf(pmf, atoms, nodes=QAC_NODES, values=None, *, mass_atol: float = QAC_MASS_ATOL):
    """Apply a monotone CDF map to a discrete PMF; return atoms, calibrated mass and diagnostics."""
    a, p = aggregate_duplicate_atoms(pmf, atoms)
    if values is None:
        return a, p.copy(), {"identity_map": True, "n_input_atoms": int(a.size)}
    cdf = np.cumsum(p)
    cdf_prev = np.concatenate(([0.0], cdf[:-1]))
    t_prev = monotone_map(cdf_prev, nodes, values)
    t_cur = monotone_map(cdf, nodes, values)
    q = np.maximum(t_cur - t_prev, 0.0)
    mass_err = float(abs(q.sum() - 1.0))
    if mass_err > float(mass_atol):
        raise CalibrationError(f"calibrated mass error {mass_err} exceeds tolerance")
    q[-1] += 1.0 - float(q.sum())
    q = np.maximum(q, 0.0)
    return a, q, {
        "algorithm_id": QAC_ALGORITHM_ID,
        "n_input_atoms": int(a.size),
        "n_unique_atoms": int(a.size),
        "n_new_atoms": 0,
        "support_preserved": True,
        "min_mass": float(np.min(q)),
        "max_mass": float(np.max(q)),
        "mass_after": float(q.sum()),
        "mass_error_before_correction": mass_err,
        "nonnegative": bool(np.all(q >= 0.0)),
        "endpoint_pinned": True,
        "monotone": True,
    }


def fit_qac_from_observations(
    pmfs_and_atoms,
    y_values,
    *,
    config: QACConfig = QACConfig(),
) -> dict:
    """Pool PMFs and observations across Origins/horizons to fit one QAC map.

    ``pmfs_and_atoms`` is ``[(atoms, pmf), ...]``; ``y_values`` has the same
    length. In the frozen evaluation each GPU/backend uses 327x4=1308 Fit PITs.
    """
    if len(pmfs_and_atoms) != len(y_values):
        raise CalibrationError("PMF count and observation count differ")
    fits, jumps = [], []
    for (atoms, pmf), y in zip(pmfs_and_atoms, y_values):
        lo, hi, jump = pit_interval(pmf, atoms, y)
        fits.append(lo)
        jumps.append(jump)
    return fit_raw_map(
        np.asarray(fits),
        np.asarray(jumps),
        config.nodes,
        shrinkage=config.shrinkage,
        minimum_fit_pits=config.minimum_fit_pits,
    )


def calibration_pit(pmf, atoms, y: float, values=None, nodes=QAC_NODES) -> float:
    """Midpoint of the calibrated PIT (diagnostic)."""
    a, q, _ = calibrate_pmf(pmf, atoms, nodes, values)
    lo, hi, _ = pit_interval(q, a, y)
    return float(lo + 0.5 * (hi - lo))


def load_map_values(payload) -> dict:
    """Read a frozen QAC map payload stored as a dictionary or a bare mapping."""
    if isinstance(payload, dict) and "maps" in payload:
        return payload["maps"]
    return payload


def qac_map_values(entry):
    """Extract the 11 mapping values from a frozen QAC map entry.

    Each GPU entry in the frozen ``A3_QAC_FITTED_MAPS.json`` is a **record**
    whose mapping values live under ``entry["values"]``, not a bare list. This
    function accepts both record dicts and bare lists, and validates the
    declared nodes, endpoints and monotonicity flags when a record is given.
    """
    if isinstance(entry, dict):
        if "values" not in entry:
            raise CalibrationError("QAC map record is missing values")
        declared_nodes = entry.get("nodes")
        if declared_nodes is not None:
            declared = np.asarray(declared_nodes, dtype=np.float64)
            if not np.allclose(declared, np.asarray(QAC_NODES), rtol=0.0, atol=0.0):
                raise CalibrationError("QAC record nodes do not match the frozen nodes")
        if entry.get("endpoints_pinned") is False:
            raise CalibrationError("QAC record declares endpoints are not pinned")
        if entry.get("monotone") is False:
            raise CalibrationError("QAC record declares a non-monotone map")
        return np.asarray(entry["values"], dtype=np.float64)
    return np.asarray(entry, dtype=np.float64)


def load_frozen_qac_maps(path, *, expected_sha256: str | None = None) -> dict:
    """Read and validate the frozen QAC mapping JSON distributed with the package.

    The frozen structure is
    ``{"algorithm":"QAC_V1","maps":{"B":{gpu: record}, "F":{...}}}``;
    each ``record`` contains 11 ``values`` plus node, endpoint and monotonicity
    declarations. This JSON contains only numeric maps; it is not refitted and
    no search is performed.
    """
    import hashlib
    import json
    from pathlib import Path

    p = Path(path)
    raw = p.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and str(expected_sha256) != actual:
        raise CalibrationError(
            f"QAC map SHA256 mismatch: expected {expected_sha256}, computed {actual}"
        )
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("algorithm") != QAC_ALGORITHM_ID:
        raise CalibrationError("QAC map file algorithm is not QAC_V1")
    maps = payload.get("maps")
    if not isinstance(maps, dict):
        raise CalibrationError("QAC map file is missing maps")
    expected_nodes = np.asarray(QAC_NODES, dtype=np.float64)
    for backend in ("B", "F"):
        if backend not in maps:
            raise CalibrationError(f"QAC maps are missing backend {backend}")
        for gpu, entry in maps[backend].items():
            v = qac_map_values(entry)
            if v.shape != expected_nodes.shape:
                raise CalibrationError(f"QAC {backend}/{gpu} node count is wrong")
            if isinstance(entry, dict):
                if entry.get("backend") not in (None, backend):
                    raise CalibrationError(f"QAC {backend}/{gpu} backend tag mismatch")
                if entry.get("gpu") not in (None, gpu):
                    raise CalibrationError(f"QAC {backend}/{gpu} GPU tag mismatch")
            if not np.all(np.isfinite(v)) or v[0] != 0.0 or v[-1] != 1.0:
                raise CalibrationError(f"QAC {backend}/{gpu} endpoint error")
            if np.any(np.diff(v) < 0.0):
                raise CalibrationError(f"QAC {backend}/{gpu} is not monotone")
    return {"payload": payload, "maps": maps, "sha256": actual}


def apply_frozen_map(
    loaded: dict,
    *,
    backend: str,
    gpu: str,
    pmf,
    atoms,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply a frozen QAC map to a discrete PMF; no new support is added."""
    maps = loaded["maps"] if "maps" in loaded else load_map_values(loaded)
    if backend not in maps or gpu not in maps[backend]:
        raise CalibrationError(f"QAC maps are missing {backend}/{gpu}")
    values = qac_map_values(maps[backend][gpu])
    out = calibrate_pmf(pmf, atoms, QAC_NODES, values)
    a, q, diagnostics = out
    diagnostics["qac_map_backend"] = backend
    diagnostics["qac_map_gpu"] = gpu
    diagnostics["qac_map_values"] = values.tolist()
    return a, q, diagnostics
