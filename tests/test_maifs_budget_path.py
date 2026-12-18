"""The best diagonal Taylor objective at each feature budget."""
from itertools import combinations

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("target", [None, 3])
def test_all_budgets_against_exhaustive_subsets(target):
    wrapper = FeatureSelectionWrapper(torch.nn.Identity(), 5, cardinality_k=target,
                                      lambda_reg=0.4)
    current = np.array([1., 0., 0., 1., 0.])
    wrapper.mask.copy_(torch.tensor(current))
    grad = np.array([4., 1., -2., 5., 0.])
    hessian = np.diag([-1., 3., -2., 4., 1.])
    order, changes = wrapper.diagonal_selection_path(grad, hessian)
    q, c = wrapper._build_qubo(grad, hessian)

    def cost(mask):
        return 0.5 * mask @ q @ mask + c @ mask

    def delta(subset):
        mask = np.zeros(5)
        mask[list(subset)] = 1
        return cost(mask) - cost(current)

    np.testing.assert_array_equal(np.sort(order), np.arange(5))
    for k in range(6):
        optimum = min(delta(row) for row in combinations(range(5), k))
        assert delta(order[:k]) == pytest.approx(optimum)
        assert changes[k] == pytest.approx(optimum)
    np.testing.assert_array_equal(wrapper.get_support(), current)


def test_real_squared_error_path_with_ties():
    wrapper = FeatureSelectionWrapper(torch.nn.Identity(), 3)
    x = torch.tensor([[1., 3., 1.]])
    loader = [(x, x.clone())]
    g, h = wrapper.compute_mask_derivatives(loader, torch.nn.MSELoss(reduction="sum"),
                                            hessian_mode="diagonal")
    order, changes = wrapper.diagonal_selection_path(g, h)
    np.testing.assert_array_equal(order, [1, 0, 2])
    np.testing.assert_allclose(changes, [11, 2, 1, 0])
    with pytest.raises(ValueError):
        wrapper.diagonal_selection_path(g[:1], h)
