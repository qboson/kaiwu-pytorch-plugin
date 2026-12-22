"""Compact QAC_V1 monotone marginal calibration.

A fixed-knot monotone piecewise-linear CDF map is fitted to randomized
probability integral transforms (PITs) of discrete forecast atoms. The map
redistributes mass only on existing physical atoms, preserving support and
total mass. Discrete PIT uses strict ``F(y-)`` and ``F(y)`` definitions with a
small ULP-scale coincidence guard for mathematically equal float atoms produced
by different arithmetic paths. This is marginal calibration only: it does not
define a joint distribution or add new support atoms.
"""

from __future__ import annotations

import numpy as np

from .config import CalibrationConfig
from .metrics import aggregate_duplicate_atoms

QAC_ALGORITHM_ID = "QAC_V1"
PIT_COINCIDENCE_ULPS = 64


class CalibrationError(RuntimeError):
    """Invalid calibration nodes, PIT intervals or probability mass."""


def validate_nodes(nodes) -> np.ndarray:
    """Validate the fixed calibration nodes."""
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


def monotone_map(u, nodes, values=None) -> np.ndarray:
    """Piecewise-linear monotone CDF map; identity when ``values is None``."""
    x = np.asarray(u, dtype=np.float64)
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
    return np.interp(np.clip(x, 0.0, 1.0), grid, mapped)


def pit_interval(
    pmf,
    atoms,
    y: float,
    *,
    coincidence_ulps: int = PIT_COINCIDENCE_ULPS,
) -> tuple[float, float, float]:
    """Return ``(F(y-), F(y), jump)`` with a ULP-scale atom coincidence guard.

    Atoms within ``coincidence_ulps`` ULPs of the observation are treated as
    equal to the observation for both bounds, so their probability jump is
    preserved despite harmless decode/label roundoff. A genuine position
    between atoms still has zero jump.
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
    f_less = float(np.sum(probability[values < observation - tolerance]))
    f_le = float(np.sum(probability[values <= observation + tolerance]))
    return f_less, f_le, float(f_le - f_less)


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
    """Fit fixed knots to randomized discrete PIT intervals and shrink to identity."""
    grid = validate_nodes(nodes)
    lower = np.asarray(f_less, dtype=np.float64)
    width = np.asarray(jump, dtype=np.float64)
    if lower.shape != width.shape or lower.ndim != 1:
        raise CalibrationError("PIT interval shapes do not match")
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(width))):
        raise CalibrationError("PIT intervals contain non-finite values")
    if np.any(lower < 0.0) or np.any(lower > 1.0) or np.any(width < 0.0):
        raise CalibrationError("PIT intervals fall outside [0,1]")
    if np.any(lower + width > 1.0 + 1e-12):
        raise CalibrationError("PIT interval upper bound exceeds 1")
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
    """Apply a monotone CDF map while keeping mass on existing physical atoms."""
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
    """Fit one QAC map from ``[(atoms, pmf), ...]`` and matching observations."""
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
    """Midpoint of the calibrated PIT for diagnostics."""
    grid = np.asarray(nodes, dtype=np.float64) if nodes is not None else CalibrationConfig().nodes
    unique_atoms, calibrated, _ = calibrate_pmf(pmf, atoms, grid, values)
    lo, hi, _ = pit_interval(calibrated, unique_atoms, y)
    return float(lo + 0.5 * (hi - lo))
