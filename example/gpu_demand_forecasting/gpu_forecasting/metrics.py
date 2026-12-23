"""Basic discrete probabilistic forecast metrics.

All metrics operate on physical demand atoms and merge duplicate atoms first
through :func:`gpu_forecasting.utils.aggregate_duplicate_atoms` (clamping
decoded demand at zero can map several residual states to one physical value).
CRPS uses its exact discrete closed form ``E|X-y| - 0.5 E|X-X'|``; no Monte
Carlo approximation is used. This module keeps only one implementation of the
basic single-distribution metrics.
"""

from __future__ import annotations

import math

import numpy as np

from .utils import MetricError, aggregate_duplicate_atoms


def _quantile_from_sorted(atoms: np.ndarray, cdf: np.ndarray, tau: float) -> float:
    """Return the first atom whose ascending CDF reaches ``tau``."""
    index = int(np.searchsorted(cdf, tau, side="left"))
    return float(atoms[min(index, atoms.size - 1)])


def pmf_quantile(pmf, atoms, tau: float) -> float:
    """Return the first ascending atom whose cumulative PMF reaches ``tau``.

    Args:
        pmf (array-like): One-dimensional probability masses.
        atoms (array-like): Matching physical atom values.
        tau (float): Quantile level in ``[0,1]``.

    Returns:
        float: Physical demand quantile.

    Raises:
        MetricError: If PMF/atoms are invalid or ``tau`` is outside ``[0,1]``.
    """
    values, probability = aggregate_duplicate_atoms(pmf, atoms)
    level = float(tau)
    if not 0.0 <= level <= 1.0:
        raise MetricError("tau must lie in [0, 1]")
    cdf = np.cumsum(probability)
    return _quantile_from_sorted(values, cdf, level)


def crps_pmf(pmf, atoms, y: float) -> float:
    """Compute exact discrete CRPS ``E|X-y| - 0.5 E|X-X'|``.

    Args:
        pmf (array-like): One-dimensional probability masses.
        atoms (array-like): Matching physical atom values in GCU.
        y (float): Observed demand in GCU.

    Returns:
        float: Exact discrete CRPS.

    Raises:
        MetricError: If PMF/atoms or observation are invalid.
    """
    values, probability = aggregate_duplicate_atoms(pmf, atoms)
    observation = float(y)
    if not math.isfinite(observation):
        raise MetricError("observation must be finite")
    expected_abs = float(np.sum(probability * np.abs(values - observation)))
    pairwise = np.abs(values[:, None] - values[None, :])
    expected_pair = float(
        np.sum((probability[:, None] * probability[None, :]) * pairwise)
    )
    return float(expected_abs - 0.5 * expected_pair)


def pinball(q: float, y: float, tau: float) -> float:
    """Compute quantile (pinball) loss.

    Args:
        q (float): Quantile forecast.
        y (float): Observation.
        tau (float): Quantile level in ``[0,1]``.

    Returns:
        float: Pinball loss.

    Raises:
        MetricError: If ``tau`` is outside ``[0,1]``.
    """
    level = float(tau)
    if not 0.0 <= level <= 1.0:
        raise MetricError("tau must lie in [0, 1]")
    difference = float(y) - float(q)
    return float(max(level * difference, (level - 1.0) * difference))


def interval_score(q_lo: float, q_hi: float, y: float, alpha: float) -> float:
    """Compute a central interval score; ``alpha=0.2`` is an 80% interval.

    Args:
        q_lo (float): Lower interval endpoint.
        q_hi (float): Upper interval endpoint.
        y (float): Observation.
        alpha (float): Miscoverage level in ``(0,1]``.

    Returns:
        float: Interval score.

    Raises:
        MetricError: If ``alpha`` is invalid or ``q_hi < q_lo``.
    """
    level = float(alpha)
    if not 0.0 < level <= 1.0:
        raise MetricError("alpha must lie in (0, 1]")
    lo, hi, observation = float(q_lo), float(q_hi), float(y)
    if hi < lo:
        raise MetricError("interval upper bound is below lower bound")
    return float(
        (hi - lo)
        + (2.0 / level) * max(0.0, lo - observation)
        + (2.0 / level) * max(0.0, observation - hi)
    )


def pmf_metrics(pmf, atoms, y: float) -> dict:
    """Compute basic marginal scores for one horizon and observation.

    Args:
        pmf (array-like): One-dimensional probability masses.
        atoms (array-like): Matching physical atom values in GCU.
        y (float): Observed demand in GCU.

    Returns:
        dict: Scores including CRPS, MAE, SSE, IS80, PICP80, Width80,
        coverage99_upper, pinball losses, quantiles, and mean.

    Raises:
        MetricError: If PMF/atoms or observation are invalid.
    """
    values, probability = aggregate_duplicate_atoms(pmf, atoms)
    observation = float(y)
    if not math.isfinite(observation):
        raise MetricError("observation must be finite")
    cdf = np.cumsum(probability)
    q10 = _quantile_from_sorted(values, cdf, 0.10)
    q50 = _quantile_from_sorted(values, cdf, 0.50)
    q90 = _quantile_from_sorted(values, cdf, 0.90)
    q95 = _quantile_from_sorted(values, cdf, 0.95)
    q99 = _quantile_from_sorted(values, cdf, 0.99)
    mean = float(np.sum(probability * values))
    return {
        "crps": crps_pmf(probability, values, observation),
        "mae": abs(q50 - observation),
        "sse": (mean - observation) ** 2,
        "is80": interval_score(q10, q90, observation, 0.20),
        "picp80": float(q10 <= observation <= q90),
        "width80": float(q90 - q10),
        "coverage99_upper": float(observation <= q99),
        "pinball10": pinball(q10, observation, 0.10),
        "pinball50": pinball(q50, observation, 0.50),
        "pinball90": pinball(q90, observation, 0.90),
        "pinball95": pinball(q95, observation, 0.95),
        "pinball99": pinball(q99, observation, 0.99),
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "q95": q95,
        "q99": q99,
        "mean": mean,
    }


def summarize_metrics(rows: list[dict]) -> dict:
    """Average per-origin metric dictionaries and add RMSE from mean SSE.

    Args:
        rows (list[dict]): Non-empty list of metric dictionaries with matching
            numeric keys.

    Returns:
        dict: Averaged metric dictionary, plus ``rmse`` when ``sse`` exists.

    Raises:
        MetricError: If ``rows`` is empty.
    """
    if not rows:
        raise MetricError("Cannot summarize an empty metric list")
    keys = list(rows[0])
    result = {
        key: float(np.mean([float(row[key]) for row in rows])) for key in keys
    }
    if "sse" in result:
        result["rmse"] = float(math.sqrt(result["sse"]))
    return result
