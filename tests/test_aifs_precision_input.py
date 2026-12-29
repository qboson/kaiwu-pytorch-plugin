"""Precision planning should not depend on half-precision storage."""

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import PrecisionSplitExplorer


@pytest.mark.parametrize("bits", [8, 16])
def test_half_precision_search_matches_exactly_representable_inputs(bits):
    """Use real SDK preprocessing without submitting a solver job."""
    # All couplings are exact powers of two, even in float16.
    matrix = np.array(
        [[0, 1 / 2, 1 / 32], [1 / 2, 0, 1 / 64], [1 / 32, 1 / 64, 0]],
        dtype=np.float16,
    )
    original = matrix.copy()
    options = dict(target_precision=bits, max_precision=bits, max_bits=12)
    reference = PrecisionSplitExplorer(**options).search(matrix.astype(np.float64))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        plan = PrecisionSplitExplorer(**options).search(matrix)

    np.testing.assert_array_equal(plan.adjusted_matrix, reference.adjusted_matrix)
    np.testing.assert_array_equal(plan.split_matrix, reference.split_matrix)
    np.testing.assert_array_equal(matrix, original)
