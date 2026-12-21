"""Empirical distributional-transform Copula: independent, optional joint-forecast enhancement module.

This module reproduces the frozen distributional-transform empirical Copula:

1. Build a per-row PIT interval ``[lo, hi]`` from the per-horizon empirical
   distribution of the Train residual library;
2. Draw a PIT interval row and a uniform random quantile within the interval;
3. Invert each horizon's marginal PMF independently to obtain one joint path.

It uses the frozen 4096-scenario exploratory budget and original marginal source;
it is an exploratory module, not a default step of CRBM-SA or QAC, and must not be
mixed into the 2048-sample CRBM-Gibbs/CRBM-SA budget ranking. This module does not
refit or run new Copula experiments; it provides frozen interval loading and
executable sampling paths for exploratory evidence only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HORIZONS = 4


class CopulaError(RuntimeError):
    """Copula interval, marginal or sample shape error."""


def tie_intervals(residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row PIT intervals of a discrete empirical distribution with frozen tie handling.

    Residuals are sorted per horizon; ``searchsorted(..., 'left')/n`` and
    ``searchsorted(..., 'right')/n`` give the lower and upper bounds of the
    randomized PIT. Repeated values receive a nonzero jump interval instead of
    breaking ties arbitrarily.
    """
    r = np.asarray(residuals, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] != HORIZONS or r.shape[0] < 1:
        raise CopulaError("residuals shape must be [n,4]")
    if not np.all(np.isfinite(r)):
        raise CopulaError("residuals contain non-finite values")
    n = r.shape[0]
    lo = np.empty_like(r)
    hi = np.empty_like(r)
    for j in range(HORIZONS):
        s = np.sort(r[:, j])
        lo[:, j] = np.searchsorted(s, r[:, j], side="left") / n
        hi[:, j] = np.searchsorted(s, r[:, j], side="right") / n
    return lo, hi


def inverse_cdf(p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Discrete distribution inversion: which atom contains cumulative mass position ``u``.

    As in the frozen implementation, ``u`` may broadcast over the trailing
    horizon dimension; count semantics ``c <= u`` are used, so zero-mass atoms
    are skipped when ``u=0``. Returned indices are clipped to the last atom.
    """
    p = np.asarray(p, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    if p.ndim < 2 or p.shape[-1] < 1:
        raise CopulaError("PMF trailing dimension must be the state dimension")
    c = np.cumsum(p, axis=-1)
    c[..., -1] = 1.0
    try:
        counts = np.sum(c <= u[..., None], axis=-1)
    except ValueError as exc:
        raise CopulaError("inversion inputs cannot be broadcast") from exc
    return np.clip(counts, 0, p.shape[-1] - 1)


def sample_copula(
    pmf: np.ndarray,
    atoms: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw joint paths from frozen Copula intervals and marginal PMFs.

    ``pmf`` and ``atoms`` have shape ``[4,128]``; ``lo``/``hi`` have shape
    ``[n_rows,4]``. Each row's PIT is drawn uniformly within ``[lo,hi]``, then
    the 4 horizons invert their marginals independently. This preserves the
    original marginals and only changes between-horizon dependence.
    """
    p = np.asarray(pmf, dtype=np.float64)
    a = np.asarray(atoms, dtype=np.float64)
    l = np.asarray(lo, dtype=np.float64)
    h = np.asarray(hi, dtype=np.float64)
    if p.shape != a.shape or p.shape[0] != HORIZONS:
        raise CopulaError("pmf/atoms shape must be [4,128]")
    if l.shape != h.shape or l.ndim != 2 or l.shape[1] != HORIZONS:
        raise CopulaError("Copula interval shape must be [n,4]")
    if np.any(h < l):
        raise CopulaError("Copula interval lower bound exceeds upper bound")
    row = rng.integers(l.shape[0], size=int(n_samples))
    u = l[row] + (h[row] - l[row]) * rng.random((int(n_samples), HORIZONS))
    u = np.minimum(u, np.nextafter(1.0, 0.0))
    # Normalize marginals to guard against floating-point roundoff in frozen assets.
    pn = p / p.sum(axis=-1, keepdims=True)
    ix = inverse_cdf(pn[None, :, :], u)
    return a[np.arange(HORIZONS)[None, :], ix]


def copula_conditional_pmf(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Exact conditional PMF (for small Oracle checks only, not for formal sampling)."""
    p = np.asarray(p, dtype=np.float64)
    l = np.asarray(lo, dtype=np.float64)
    h = np.asarray(hi, dtype=np.float64)
    if p.ndim != 2 or l.shape != h.shape or l.shape[1] != p.shape[0]:
        raise CopulaError("Invalid conditional PMF input shape")
    if p.ndim != 2 or np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p.sum(axis=1) <= 0.0):
        raise CopulaError("Conditional PMF must be a non-negative finite [H,K] matrix")
    if np.any(~np.isfinite(l)) or np.any(~np.isfinite(h)):
        raise CopulaError("Copula bounds must be finite")
    if np.any(l < 0.0) or np.any(h > 1.0) or np.any(h < l):
        raise CopulaError("Copula bounds must satisfy 0 <= lo <= hi <= 1")
    if np.any(h == l):
        raise CopulaError("Degenerate zero-width interval has no conditional PMF")
    pn = p / p.sum(axis=1, keepdims=True)
    c = np.concatenate((np.zeros((pn.shape[0], 1)), np.cumsum(pn, axis=-1)), axis=-1)
    c[:, -1] = 1.0
    num = np.maximum(0.0, np.minimum(h[:, :, None], c[None, :, 1:]) -
                     np.maximum(l[:, :, None], c[None, :, :-1]))
    den = (h - l)[:, :, None]
    return num / den


@dataclass
class FrozenCopula:
    """Frozen Copula intervals and their source identity."""

    lo: np.ndarray
    hi: np.ndarray
    provenance: dict

    def __post_init__(self) -> None:
        self.lo = np.asarray(self.lo, dtype=np.float64)
        self.hi = np.asarray(self.hi, dtype=np.float64)
        if self.lo.shape != self.hi.shape or self.lo.ndim != 2 or self.lo.shape[1] != HORIZONS:
            raise CopulaError("Invalid frozen Copula interval shape")
        if np.any(self.lo < 0.0) or np.any(self.hi > 1.0) or np.any(self.hi < self.lo):
            raise CopulaError("Frozen Copula interval out of bounds or reversed")

    def sample(self, pmf, atoms, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        return sample_copula(pmf, atoms, self.lo, self.hi, n_samples, rng)

    @classmethod
    def load(cls, path, provenance: dict | None = None) -> "FrozenCopula":
        with np.load(path, allow_pickle=False) as z:
            return cls(lo=z["lo"], hi=z["hi"], provenance=dict(provenance or {}))

    @classmethod
    def from_residual_library(
        cls,
        residuals: np.ndarray,
        *,
        provenance: dict | None = None,
    ) -> "FrozenCopula":
        """Construct PIT intervals from the frozen Train residual library.

        The dependence intervals of the frozen Copula come from the same Train
        residual library, while marginals come from the Residual LSTM conditional
        PMF; the implementation must construct intervals directly from the frozen
        residual NPZ rather than requiring the user to refit.
        """
        lo, hi = tie_intervals(np.asarray(residuals, dtype=np.float64))
        return cls(lo=lo, hi=hi, provenance=dict(provenance or {}))


def load_frozen_residual_intervals(
    path,
    *,
    expected_sha256: str | None = None,
    array_key: str = "residuals",
) -> FrozenCopula:
    """Read a frozen residual NPZ and construct Copula intervals.

    Accepted keys, in order, are ``residuals``, ``train_residuals`` and ``r``;
    an NPZ containing a single 2D array is also accepted. Returned intervals
    correspond row-by-row to the frozen residuals.
    """
    import hashlib
    from pathlib import Path

    p = Path(path)
    raw = p.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and str(expected_sha256) != actual:
        raise CopulaError(
            f"Residual library SHA256 mismatch: expected {expected_sha256}, computed {actual}"
        )
    with np.load(p, allow_pickle=False) as z:
        files = list(z.files)
        keys = [k for k in (array_key, "residuals", "train_residuals", "r") if k in files]
        if keys:
            residuals = np.asarray(z[keys[0]], dtype=np.float64)
            used_key = keys[0]
        elif all(f"residual_h{h}" in files for h in range(1, HORIZONS + 1)):
            residuals = np.stack(
                [np.asarray(z[f"residual_h{h}"], dtype=np.float64)
                 for h in range(1, HORIZONS + 1)],
                axis=1,
            )
            used_key = "residual_h1..h4"
        elif len(files) == 1:
            residuals = np.asarray(z[files[0]], dtype=np.float64)
            used_key = files[0]
        else:
            raise CopulaError(f"No residual array found in {p}")
    return FrozenCopula.from_residual_library(
        residuals,
        provenance={"path": str(p), "sha256": actual, "array_key": used_key},
    )
