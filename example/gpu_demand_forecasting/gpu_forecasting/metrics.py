"""Basic discrete probabilistic forecast metrics on physical demand atoms.

All functions operate on one-dimensional probability mass functions (PMFs)
over ascending physical demand atoms in GCU. Before scoring, duplicate atoms
are merged and masses normalized through
:func:`gpu_forecasting.utils.aggregate_duplicate_atoms` (clamping decoded
demand at zero can map several residual states to one physical value). CRPS
uses its exact discrete closed form ``E|X-y| - 0.5 E|X-X'|`` with no Monte
Carlo approximation. Scores are expressed in GCU (CRPS, MAE, interval
score/width, pinball, quantiles, mean), squared GCU for SSE, and dimensionless
probabilities for coverage indicators. This module keeps a single
implementation shared by forecast evaluation and diagnostics.
"""

from __future__ import annotations

import math

import numpy as np

from .utils import MetricError, aggregate_duplicate_atoms


def _quantile_from_sorted(atoms: np.ndarray, cdf: np.ndarray, tau: float) -> float:
    """Return the first atom whose ascending CDF reaches ``tau``.

    Uses left insertion in a non-decreasing CDF and clips the index to the
    last atom; atoms are in GCU and ``tau`` is a probability level in ``[0,1]``.
    """
    index = int(np.searchsorted(cdf, tau, side="left"))
    return float(atoms[min(index, atoms.size - 1)])


def pmf_quantile(pmf, atoms, tau: float) -> float:
    """Return the first ascending atom whose cumulative PMF reaches ``tau``.

    Args:
        pmf (array-like): One-dimensional non-negative probability masses.
        atoms (array-like): Matching physical atom values in GCU.
        tau (float): Quantile level in ``[0,1]``.

    Returns:
        float: Physical demand quantile in GCU.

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

    The first term is the probability-weighted absolute error to observation
    ``y``; the second subtracts half the probability-weighted pairwise absolute
    difference between independent draws ``X, X'``. Both terms and the result
    are in GCU.

    Args:
        pmf (array-like): One-dimensional probability masses.
        atoms (array-like): Matching physical atom values in GCU.
        y (float): Observed demand in GCU.

    Returns:
        float: Exact discrete CRPS in GCU.

    Raises:
        MetricError: If PMF/atoms or observation are invalid.
    """
    values, probability = aggregate_duplicate_atoms(pmf, atoms)
    observation = float(y)
    if not math.isfinite(observation):
        raise MetricError("observation must be finite")
    # E|X-y| over atoms and 0.5 * E|X-X'| over all ordered atom pairs; all
    # values are GCU, so return units are GCU.
    expected_abs = float(np.sum(probability * np.abs(values - observation)))
    pairwise = np.abs(values[:, None] - values[None, :])
    expected_pair = float(
        np.sum((probability[:, None] * probability[None, :]) * pairwise)
    )
    return float(expected_abs - 0.5 * expected_pair)


def pinball(q: float, y: float, tau: float) -> float:
    """Compute quantile (pinball) loss in the observation's units (GCU).

    Args:
        q (float): Quantile forecast in GCU.
        y (float): Observation in GCU.
        tau (float): Quantile level in ``[0,1]``.

    Returns:
        float: Pinball loss in GCU (>= 0).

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

    The score is width ``q_hi - q_lo`` plus ``2/alpha`` times any exceedance
    outside the interval; all demand quantities are in GCU.

    Args:
        q_lo (float): Lower interval endpoint in GCU.
        q_hi (float): Upper interval endpoint in GCU.
        y (float): Observation in GCU.
        alpha (float): Miscoverage level in ``(0,1]`` (0.2 for 80% central).

    Returns:
        float: Interval score in GCU.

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
        dict: Scores including CRPS (GCU), MAE (GCU, median absolute error),
        SSE (GCU^2, mean squared error), IS80/Width80/pinball losses/quantiles/
        mean (GCU), and PICP80/coverage99_upper (dimensionless 0/1 indicators).

    Raises:
        MetricError: If PMF/atoms or observation are invalid.
    """
    values, probability = aggregate_duplicate_atoms(pmf, atoms)
    observation = float(y)
    if not math.isfinite(observation):
        raise MetricError("observation must be finite")
    # Quantiles use deterministic left-continuous empirical CDF convention.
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

    Each numeric key is averaged with equal weight across ``rows``. If ``sse``
    (squared GCU) is present, ``rmse`` (GCU) is added as
    ``sqrt(mean(sse))``; coverage and interval metrics are averaged as-is.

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
    # Equal-weight unweighted mean per key; RMSE is derived after averaging SSE.
    keys = list(rows[0])
    result = {
        key: float(np.mean([float(row[key]) for row in rows])) for key in keys
    }
    if "sse" in result:
        result["rmse"] = float(math.sqrt(result["sse"]))
    return result
