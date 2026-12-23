"""Check the dense workspace budget and all terms of the mask objective."""
import itertools
import tracemalloc

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.optimization.plugin import _CARDINALITY_PENALTY


def test_penalty_does_not_allocate_another_dense_matrix():
    n = 1024
    wrapper = FeatureSelectionWrapper(torch.nn.Identity(), n, cardinality_k=8)
    hessian = np.eye(n, dtype=np.float32)
    hessian.setflags(write=False)
    gradient = np.zeros(n)
    if tracemalloc.is_tracing():
        pytest.skip("another allocation trace is active")
    tracemalloc.start()
    try:
        matrix, _ = wrapper._build_qubo(gradient, hessian)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if current < matrix.nbytes:
        pytest.skip("this NumPy allocator does not report array storage")
    assert peak < 2 * matrix.nbytes
    assert matrix.dtype == np.float64 and matrix.flags.writeable


@pytest.mark.parametrize("k", [None, 0, 2])
def test_quadratic_matches_expansion_for_every_mask(k):
    hessian = np.array([[1., -0.5, 1.5], [-0.5, 2., 0.], [1.5, 0., 3.]])
    hessian.setflags(write=False)
    gradient = np.array([0.25, 1.5, -0.75])
    current = np.array([1., 0., 1.])
    wrapper = FeatureSelectionWrapper(torch.nn.Identity(), 3, lambda_reg=0.1, cardinality_k=k)
    wrapper.mask.copy_(torch.tensor(current))
    matrix, linear = wrapper._build_qubo(gradient, hessian)
    assert not np.shares_memory(matrix, hessian)
    for row in itertools.product([0, 1], repeat=3):
        x = np.array(row)
        expected = 0.5 * x @ hessian @ x + (gradient - hessian @ current + 0.1) @ x
        if k is not None:
            expected += _CARDINALITY_PENALTY * ((x.sum() - k) ** 2 - k ** 2)
        assert 0.5 * x @ matrix @ x + linear @ x == pytest.approx(expected)


def test_custom_cardinality_penalty_is_broadcast_without_a_unit_matrix():
    wrapper = FeatureSelectionWrapper(
        torch.nn.Identity(), 3, cardinality_k=1, cardinality_penalty=2.25, lambda_reg=0.0
    )
    matrix, linear = wrapper._build_qubo(np.zeros(3), np.zeros((3, 3)))
    np.testing.assert_array_equal(matrix, np.full((3, 3), 4.5))
    np.testing.assert_array_equal(linear, np.full(3, -4.5))
