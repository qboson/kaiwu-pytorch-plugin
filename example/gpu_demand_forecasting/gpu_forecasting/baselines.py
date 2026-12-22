"""Minimal Persistence probability baseline.

The baseline uses the empirical distribution of training residuals
``target - anchor`` for each horizon and shifts it by the current origin
anchor, clamping at zero. It intentionally replaces the historical ETS,
Residual-LSTM and frozen-asset baseline systems.
"""

from __future__ import annotations

import numpy as np

from .config import HORIZONS
from .metrics import empirical_pmf


class PersistenceBaseline:
    """Empirical training-residual Persistence distribution."""

    def __init__(self, residuals: np.ndarray):
        values = np.asarray(residuals, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != HORIZONS or values.shape[0] < 1:
            raise ValueError(
                f"training residuals must have shape [N,{HORIZONS}] with N >= 1"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("training residuals contain non-finite values")
        self.residuals = values.copy()

    @classmethod
    def fit_from_bundle(cls, train_bundle) -> "PersistenceBaseline":
        """Fit residuals from a training OriginBundle only."""
        return cls(train_bundle.residuals)

    def pmfs_by_horizon(self, anchor: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return per-horizon empirical PMFs for one origin anchor."""
        output = []
        for horizon in range(HORIZONS):
            values = np.maximum(0.0, float(anchor) + self.residuals[:, horizon])
            output.append(empirical_pmf(values))
        return output

    def forecast_bundle(self, bundle) -> list[dict]:
        """Forecast every Origin in a bundle using its anchors."""
        predictions = []
        for index, origin in enumerate(bundle.origins):
            predictions.append(
                {
                    "origin": int(origin),
                    "pmfs": self.pmfs_by_horizon(float(bundle.anchors[index])),
                    "meta": {"backend": "persistence"},
                }
            )
        return predictions
