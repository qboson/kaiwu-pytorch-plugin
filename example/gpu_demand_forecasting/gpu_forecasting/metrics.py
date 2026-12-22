"""Basic discrete probabilistic forecast metrics.

All metrics place probability mass on physical demand atoms and merge
duplicate atoms first (clamping decoded demand at zero can map several residual
states to the same value). CRPS uses its exact discrete closed form
``E|X-y| - 0.5 E|X-X'|``; no Monte Carlo approximation is used. This module
keeps one implementation of the basic metrics and excludes historical
multi-GPU tables, composite indices and bootstrap machinery.
"""

from __future__ import annotations

import math

import numpy as np


class MetricError(RuntimeError):
    """Invalid probability, atom or scoring input."""


def aggregate_duplicate_atoms(pmf, atoms) -> tuple[np.ndarray, np.ndarray]:
    """Merge duplicate physical atoms and normalize the resulting PMF."""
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
    """Return ``(atoms, pmf)`` for finite samples, merging duplicates."""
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


def _quantile_from_sorted(atoms: np.ndarray, cdf: np.ndarray, tau: float) -> float:
    index = int(np.searchsorted(cdf, tau, side="left"))
    return float(atoms[min(index, atoms.size - 1)])


def pmf_quantile(pmf, atoms, tau: float) -> float:
    """First ascending atom whose cumulative PMF reaches ``tau``."""
    values, probability = aggregate_duplicate_atoms(pmf, atoms)
    level = float(tau)
    if not 0.0 <= level <= 1.0:
        raise MetricError("tau must lie in [0, 1]")
    cdf = np.cumsum(probability)
    return _quantile_from_sorted(values, cdf, level)


def crps_pmf(pmf, atoms, y: float) -> float:
    """Exact discrete CRPS ``E|X-y| - 0.5 E|X-X'|`` after merging atoms."""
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
    """Quantile (pinball) loss."""
    level = float(tau)
    if not 0.0 <= level <= 1.0:
        raise MetricError("tau must lie in [0, 1]")
    difference = float(y) - float(q)
    return float(max(level * difference, (level - 1.0) * difference))


def interval_score(q_lo: float, q_hi: float, y: float, alpha: float) -> float:
    """Central interval score; ``alpha=0.2`` is an 80 percent interval."""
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
    """Basic marginal scores for one forecast horizon and observation."""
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
    """Average per-origin metric dictionaries, adding RMSE from mean SSE."""
    if not rows:
        raise MetricError("Cannot summarize an empty metric list")
    keys = list(rows[0])
    result = {
        key: float(np.mean([float(row[key]) for row in rows])) for key in keys
    }
    if "sse" in result:
        result["rmse"] = float(math.sqrt(result["sse"]))
    return result
