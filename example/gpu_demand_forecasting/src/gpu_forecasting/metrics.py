"""Probabilistic forecast evaluation metrics: CRPS, Pinball, interval score, joint ES/VS and composite index.

All scores place discrete probability mass on its true physical atoms; duplicate
states at the same physical value are merged first. CRPS uses the exact closed form
for a discrete distribution (equivalent to ``E|X-y| - 0.5 E|X-X'|``) rather than a
random-sample approximation. Joint scores use the frozen two-group independent-sample
unbiased ES/VS estimators. Projections onto the common grid use frozen bucket edges
and left-sided searchsorted semantics. The block bootstrap in ``block_indices`` draws
contiguous circular blocks of Origins for a fixed number of replicates.
"""
from __future__ import annotations

import math

import numpy as np


class MetricError(RuntimeError):
    """Invalid scoring input."""


def aggregate_duplicate_atoms(pmf, atoms) -> tuple[np.ndarray, np.ndarray]:
    """Merge duplicate states by physical atom; return ascending atoms and non-negative mass."""
    p = np.asarray(pmf, dtype=np.float64)
    a = np.asarray(atoms, dtype=np.float64)
    if p.shape != a.shape or p.ndim != 1:
        raise MetricError("PMF and atoms shapes do not match")
    if np.any(~np.isfinite(p)) or np.any(~np.isfinite(a)):
        raise MetricError("PMF or atoms contain non-finite values")
    if np.any(p < 0.0):
        raise MetricError("PMF contains negative mass")
    total = float(p.sum())
    if total <= 0.0:
        raise MetricError("PMF total mass is zero")
    p = p / total
    uniq, inv = np.unique(a, return_inverse=True)
    mass = np.bincount(inv, weights=p, minlength=uniq.size).astype(np.float64)
    return uniq, mass


def crps_pmf(pmf, atoms, y: float) -> float:
    """CRPS of a discrete distribution at a single observation (exact closed form after merging duplicate atoms)."""
    a, p = aggregate_duplicate_atoms(pmf, atoms)
    e_abs = float(np.sum(p * np.abs(a - float(y))))
    diff = np.abs(a[:, None] - a[None, :])
    e_pair = float(np.sum((p[:, None] * p[None, :]) * diff))
    return float(e_abs - 0.5 * e_pair)


def pinball(q: float, y: float, tau: float) -> float:
    """Quantile (Pinball) loss."""
    q, y, tau = float(q), float(y), float(tau)
    return float(max(tau * (y - q), (tau - 1.0) * (y - q)))


def interval_score(q_lo: float, q_hi: float, y: float, alpha: float) -> float:
    """Central interval score; ``alpha=0.2`` corresponds to an 80% interval."""
    lo, hi, y = float(q_lo), float(q_hi), float(y)
    return float((hi - lo) + (2.0 / float(alpha)) * max(0.0, lo - y) +
                 (2.0 / float(alpha)) * max(0.0, y - hi))


def pmf_quantile(pmf, atoms, tau: float) -> float:
    """Quantile of a discrete PMF (first atom whose ascending cumulative mass reaches tau)."""
    a, p = aggregate_duplicate_atoms(pmf, atoms)
    tau = float(tau)
    if not 0.0 <= tau <= 1.0:
        raise MetricError("tau out of range [0,1]")
    cdf = np.cumsum(p)
    idx = int(np.searchsorted(cdf, tau, side="left"))
    return float(a[min(idx, a.size - 1)])


def pmf_mean(pmf, atoms) -> float:
    a, p = aggregate_duplicate_atoms(pmf, atoms)
    return float(np.sum(p * a))


def pmf_metrics(pmf, atoms, y: float) -> dict:
    """Complete marginal scoring for one Origin/horizon."""
    a, p = aggregate_duplicate_atoms(pmf, atoms)
    yy = float(y)
    mean = float(np.sum(p * a))
    cdf = np.cumsum(p)
    q10 = float(a[min(np.searchsorted(cdf, 0.10, side="left"), a.size - 1)])
    q50 = float(a[min(np.searchsorted(cdf, 0.50, side="left"), a.size - 1)])
    q90 = float(a[min(np.searchsorted(cdf, 0.90, side="left"), a.size - 1)])
    q95 = float(a[min(np.searchsorted(cdf, 0.95, side="left"), a.size - 1)])
    q99 = float(a[min(np.searchsorted(cdf, 0.99, side="left"), a.size - 1)])
    is80 = interval_score(q10, q90, yy, 0.20)
    return {
        "crps": crps_pmf(p, a, yy),
        "mae": abs(q50 - yy),
        "sse": (mean - yy) ** 2,
        "is80": is80,
        "picp80": float(q10 <= yy <= q90),
        "width80": float(q90 - q10),
        "coverage99_upper": float(yy <= q99),
        "pinball10": pinball(q10, yy, 0.10),
        "pinball50": pinball(q50, yy, 0.50),
        "pinball90": pinball(q90, yy, 0.90),
        "pinball95": pinball(q95, yy, 0.95),
        "pinball99": pinball(q99, yy, 0.99),
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "q95": q95,
        "q99": q99,
        "mean": mean,
    }


def support_edges(support) -> np.ndarray:
    """Recover 129 bucket edges from the frozen 128 bucket centres.

    Frozen assets register centres as ``support``; edges are the midpoints between
    adjacent centres, with each end extrapolated by half a bucket width. This
    recovery is used only to project continuous predictions onto the same discrete
    grid and does not change the atoms.
    """
    s = np.asarray(support, dtype=np.float64).reshape(-1)
    if s.size < 2 or np.any(~np.isfinite(s)) or np.any(np.diff(s) <= 0.0):
        raise MetricError("support must contain at least two strictly increasing finite centres")
    edges = np.empty(s.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (s[:-1] + s[1:])
    edges[0] = s[0] - 0.5 * (s[1] - s[0])
    edges[-1] = s[-1] + 0.5 * (s[-1] - s[-2])
    return edges


def project_values_to_grid(values, edges) -> np.ndarray:
    """Frozen common-grid projection: ``searchsorted(edges[1:-1], x, side='left')``."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    e = np.asarray(edges, dtype=np.float64).reshape(-1)
    if e.size < 3 or np.any(np.diff(e) <= 0.0):
        raise MetricError("grid edges must be strictly increasing and contain at least 3 entries")
    return np.searchsorted(e[1:-1], v, side="left").astype(np.int64)


def project_pmf_to_grid(pmf, atoms, edges, support) -> tuple[np.ndarray, np.ndarray]:
    """Project a discrete PMF onto the common grid; return grid mass and grid atoms."""
    a, p = aggregate_duplicate_atoms(pmf, atoms)
    s = np.asarray(support, dtype=np.float64).reshape(-1)
    e = np.asarray(edges, dtype=np.float64).reshape(-1)
    if e.size != s.size + 1:
        raise MetricError("number of grid edges must equal number of support points + 1")
    # Mass stays on atoms; the bucket an atom falls into is determined solely by
    # the frozen left-sided searchsorted.
    ix = project_values_to_grid(a, e)
    mass = np.bincount(ix, weights=p, minlength=s.size).astype(np.float64)
    return s, mass


def grid_metrics(values, y: float, *, support, edges) -> dict:
    """Complete marginal scoring after projecting a set of continuous samples onto the common grid."""
    s, mass = project_pmf_to_grid(
        np.full(len(np.asarray(values).reshape(-1)), 1.0 / np.asarray(values).size),
        np.asarray(values).reshape(-1), edges, support,
    )
    out = pmf_metrics(mass, s, y)
    out["grid_projection"] = "SEARCHSORTED_EDGES_1_MINUS_1_SIDE_LEFT"
    out["grid_atoms"] = int(s.size)
    return out


def empirical_pmf(values, weights=None, *, support: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Empirical PMF of a finite sample; duplicate samples contribute their full multiplicity to the atom.

    If ``support`` is given, weight is summed onto those atoms only (samples outside
    the support are dropped).
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        raise MetricError("empirical distribution has no samples")
    if weights is None:
        w = np.full(v.size, 1.0 / v.size, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != v.size or np.any(w < 0.0) or not np.all(np.isfinite(w)):
            raise MetricError("weights shape does not match samples or weights are invalid")
        if float(w.sum()) <= 0.0:
            raise MetricError("weights must have positive total mass")
        w = w / w.sum()
    if support is None:
        return aggregate_duplicate_atoms(w, v)
    atoms = np.asarray(support, dtype=np.float64)
    p = np.array([w[v == a].sum() for a in atoms], dtype=np.float64)
    return atoms, p


def energy_score_two_groups(group_a: np.ndarray, group_b: np.ndarray, y: np.ndarray) -> float:
    """Frozen two-group independent-sample energy score estimate: 0.5(E|A-y|+E|B-y|)-0.5 E|A-B|.

    ``group_a`` and ``group_b`` have shape ``[n, d]`` and ``y`` has shape ``[d]``.
    """
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or yy.shape != (a.shape[1],):
        raise MetricError("Invalid ES input shape")
    ea = np.linalg.norm(a - yy[None, :], axis=1).mean()
    eb = np.linalg.norm(b - yy[None, :], axis=1).mean()
    eab = np.linalg.norm(a - b, axis=1).mean()
    return float(0.5 * (ea + eb) - 0.5 * eab)


def variogram_score_two_groups(group_a: np.ndarray, group_b: np.ndarray, y: np.ndarray) -> float:
    """Frozen pairwise variogram score (VS) using two independent sample groups.

    For each pair i<j, let d = sqrt(|y_i-y_j|), ea/eb be the sample means of
    sqrt(|a_i-a_j|) and sqrt(|b_i-b_j|), and average (d-ea)(d-eb) over pairs.
    """
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or yy.shape != (a.shape[1],):
        raise MetricError("Invalid VS input shape")
    i, j = np.triu_indices(a.shape[1], 1)
    d = np.sqrt(np.abs(yy[i] - yy[j]))
    ea = np.sqrt(np.abs(a[:, i] - a[:, j])).mean(axis=0)
    eb = np.sqrt(np.abs(b[:, i] - b[:, j])).mean(axis=0)
    return float(np.mean((d - ea) * (d - eb)))


def _crps_sorted(values: np.ndarray, z: float) -> float:
    """Unbiased CRPS for a 1D sample (sorted U-statistic, frozen formula)."""
    s = np.sort(np.asarray(values, dtype=np.float64))
    n = s.size
    if n < 2:
        raise MetricError("CRPS requires at least 2 samples")
    return float(np.abs(s - float(z)).mean() - np.dot(2 * np.arange(n) - n + 1, s) / (n * (n - 1)))


def joint_scores_two_groups(group_a: np.ndarray, group_b: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    """Frozen joint scoring: ES/VS, max/sum CRPS, intervals and event Brier scores.

    Inputs are two independent sample groups ``[n,4]`` and one 4-dimensional
    observed path. The threshold defines ``any``/``all`` exceedance events.
    PICP/Width/Coverage use the frozen sorted-sample ``ceil(q*n)-1`` index without
    interpolation. This function only reproduces the frozen scoring definition and
    does not run new experiments.
    """
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or yy.shape != (a.shape[1],):
        raise MetricError("Invalid joint scoring input shape")
    out = {
        "ES": energy_score_two_groups(a, b, yy),
        "VS": variogram_score_two_groups(a, b, yy),
    }
    x = np.concatenate([a, b], axis=0)
    for name, values, z in (("max", x.max(axis=1), yy.max()), ("sum", x.sum(axis=1), yy.sum())):
        s = np.sort(values)
        n = s.size
        crps = float(np.abs(s - z).mean() - np.dot(2 * np.arange(n) - n + 1, s) / (n * (n - 1)))
        # Frozen joint.py semantics: sorted-sample ceil(q*n)-1 index without interpolation.
        lo, hi, q99 = s[np.ceil(np.array([0.10, 0.90, 0.99]) * n).astype(int) - 1]
        out[name + "_CRPS"] = crps
        out[name + "_PICP80"] = float(lo <= z <= hi)
        out[name + "_Width80"] = float(hi - lo)
        out[name + "_Coverage99"] = float(z <= q99)
    ev_any_a = (a > float(threshold)).any(axis=1)
    ev_any_b = (b > float(threshold)).any(axis=1)
    truth_any = bool((yy > float(threshold)).any())
    pa, pb = float(ev_any_a.mean()), float(ev_any_b.mean())
    out["any_prob"] = 0.5 * (pa + pb)
    out["any_BS"] = float((pa - truth_any) * (pb - truth_any))
    ev_all_a = (a > float(threshold)).all(axis=1)
    ev_all_b = (b > float(threshold)).all(axis=1)
    truth_all = bool((yy > float(threshold)).all())
    pa2, pb2 = float(ev_all_a.mean()), float(ev_all_b.mean())
    out["all_prob"] = 0.5 * (pa2 + pb2)
    out["all_BS"] = float((pa2 - truth_all) * (pb2 - truth_all))
    return out


def composite_index(model_metrics: dict, persistence_metrics: dict) -> dict:
    """Four-dimensional composite index ``D_m`` and ``100/D_m``.

    Each dimension is a model/persistence ratio: distribution CRPS, the mean of
    point-forecast MAE and RMSE ratios, IS80, and the mean of upper-tail
    P90/P95/P99 Pinball ratios. ``D_m`` is the arithmetic mean of the four
    dimensions and ``index_100_over_D`` is ``100/D_m``. If any ratio has a
    non-finite or non-positive persistence denominator, ``D_m`` and
    ``index_100_over_D`` are None. ``pin99_only_ratio`` and
    ``pin99_only_index`` are reported separately; the P99-only ratio must be
    aggregated over GPUs before inverting to ``100/r`` and must not reuse the
    P90/P95/P99 mean. When a dimension is unavailable, the early-return result
    keeps ``pin99_only_ratio`` if it exists but sets ``pin99_only_index`` to
    None. The index is descriptive, not a production admission score.
    """
    def ratio(num, den):
        if not (np.isfinite(num) and np.isfinite(den)) or den <= 0.0:
            return None
        return float(num / den)

    r_dist = ratio(model_metrics["crps"], persistence_metrics["crps"])
    r_mae = ratio(model_metrics["mae"], persistence_metrics["mae"])
    r_rmse = ratio(model_metrics["rmse"], persistence_metrics["rmse"])
    r_is = ratio(model_metrics["is80"], persistence_metrics["is80"])
    r90 = ratio(model_metrics["pinball90"], persistence_metrics["pinball90"])
    r95 = ratio(model_metrics["pinball95"], persistence_metrics["pinball95"])
    r99 = ratio(model_metrics["pinball99"], persistence_metrics["pinball99"])
    point = None if (r_mae is None or r_rmse is None) else float((r_mae + r_rmse) / 2.0)
    upper = None if any(x is None for x in (r90, r95, r99)) else float((r90 + r95 + r99) / 3.0)
    dims = [r_dist, point, r_is, upper]
    if any(x is None for x in dims):
        return {"D_m": None, "index_100_over_D": None, "dims": {
            "distribution_crps": r_dist, "point_mae_rmse": point,
            "interval_is80": r_is, "upper_pinball_p90_p95_p99": upper,
        }, "pin99_only_ratio": r99, "pin99_only_index": None}
    d = float(np.mean(dims))
    return {
        "D_m": d,
        "index_100_over_D": float(100.0 / d) if d > 0 else None,
        "dims": {
            "distribution_crps": float(r_dist),
            "point_mae_rmse": float(point),
            "interval_is80": float(r_is),
            "upper_pinball_p90_p95_p99": float(upper),
        },
        # P99-only sensitivity: its ratio must be aggregated over the six GPUs
        # *before* inverting 100/r; it must never reuse the P90/P95/P99 mean.
        "pin99_only_ratio": float(r99) if r99 is not None else None,
        "pin99_only_index": float(100.0 / r99) if r99 is not None and r99 > 0 else None,
    }


def block_indices(n: int, block: int, reps: int, seed: int) -> np.ndarray:
    """Circular contiguous-block bootstrap indices; frozen parameters reproduce the 2000-replicate bootstrap.

    Returns an ``[reps, n]`` int64 index array. For each replicate,
    ``ceil(n/block)`` start positions are drawn uniformly from ``0..n-1`` and
    circular blocks of length ``block`` are concatenated and truncated to ``n``.
    """
    if int(n) <= 0 or int(block) <= 0 or int(reps) <= 0:
        raise MetricError("block_indices requires positive n, block and reps")
    rng = np.random.default_rng(int(seed))
    n_blocks = int(math.ceil(int(n) / int(block)))
    out = np.empty((int(reps), int(n)), dtype=np.int64)
    for r in range(int(reps)):
        starts = rng.integers(0, int(n), size=n_blocks)
        idx = np.concatenate([(int(s) + np.arange(int(block))) % int(n) for s in starts])[: int(n)]
        out[r] = idx
    return out


def empirical_coverage(values_per_origin: np.ndarray, y_per_origin: np.ndarray, threshold: float) -> float:
    """Difference between forecast and observed exceedance rates above threshold (auxiliary diagnostic)."""
    v = np.asarray(values_per_origin, dtype=np.float64)
    yy = np.asarray(y_per_origin, dtype=np.float64)
    return float(np.mean(v > float(threshold)) - np.mean(yy > float(threshold)))
