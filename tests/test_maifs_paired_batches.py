"""Batch boundaries are the last opportunity to detect shifted labels."""
import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("sizes, budget", [([(2, 1), (1, 2)], None), ([(2, 3)], 1)])
def test_bad_pairs_never_reach_the_model(sizes, budget):
    wrapper = FeatureSelectionWrapper(nn.Linear(2, 1), 2)
    seen = []
    wrapper.model.register_forward_pre_hook(lambda *_: seen.append(True))
    loader = [(torch.ones(n, 2), torch.ones(m, 1)) for n, m in sizes]
    with pytest.raises(ValueError, match="matching input and target batch sizes"):
        wrapper.compute_mask_derivatives(loader, nn.MSELoss(), max_samples=budget)
    assert not seen


def test_correct_pairs_with_partial_final_batch():
    wrapper = FeatureSelectionWrapper(nn.Linear(2, 1), 2)
    x = torch.arange(10.).reshape(5, 2)
    y = x[:, 1:]
    actual = wrapper.compute_mask_derivatives(
        [(x[:2], y[:2]), (x[2:], y[2:])], nn.MSELoss(), max_samples=4
    )
    expected = wrapper.compute_mask_derivatives([(x[:4], y[:4])], nn.MSELoss())
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value, reference)
