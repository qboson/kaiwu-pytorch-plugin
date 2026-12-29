"""Regression tests for GCD-based min_increment resolution in PrecisionSplitExplorer."""

import numpy as np

from kaiwu.torch_plugin.optimization.qubo import PrecisionSplitExplorer


def test_resolve_min_increment_uses_gcd_for_integer_grid():
    """Unique values {0, 6, 10} have adjacent diffs {6, 4} whose true grid step is gcd=2."""
    mat = np.array([[0.0, 6.0], [6.0, 10.0]], dtype=np.float64)
    assert PrecisionSplitExplorer._resolve_min_increment(mat, None) == 2.0


def test_resolve_min_increment_preserves_explicit_override():
    """Explicit min_increment argument must be returned unchanged."""
    mat = np.array([[0.0, 6.0], [6.0, 10.0]], dtype=np.float64)
    assert PrecisionSplitExplorer._resolve_min_increment(mat, 0.5) == 0.5


def test_resolve_min_increment_handles_non_integer_floats():
    """Non-integer float differences fall back to positive_diff.min()."""
    mat = np.array([[0.0, 0.25], [0.25, 0.75]], dtype=np.float64)
    assert PrecisionSplitExplorer._resolve_min_increment(mat, None) == 0.25
