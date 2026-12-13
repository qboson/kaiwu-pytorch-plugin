"""Both feature-selection training paths require scalar tensor losses."""

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("result", [1.0, np.float64(2), None, torch.ones(1)])
@pytest.mark.parametrize("path", ["fit", "derivatives"])
def test_invalid_loss_stops_before_autograd(result, path):
    wrapper = FeatureSelectionWrapper(nn.Linear(2, 1), feature_dim=2)
    optimizer = torch.optim.Adam(wrapper.parameters())
    data = [(torch.ones(2, 2), torch.zeros(2, 1))]

    def loss_fn(predictions, target):
        return result

    with pytest.raises(ValueError, match="loss_fn must return a scalar tensor"):
        if path == "fit":
            wrapper.fit_weights(data, loss_fn, optimizer, train_epochs=1)
        else:
            wrapper.compute_mask_derivatives(data, loss_fn)
    assert not optimizer.state
    assert wrapper.training and all(p.requires_grad for p in wrapper.parameters())


def test_scalar_tensor_still_differentiates():
    model = nn.Linear(2, 1, bias=False)
    nn.init.ones_(model.weight)
    wrapper = FeatureSelectionWrapper(model, feature_dim=2)
    data = [(torch.ones(2, 2), torch.zeros(2, 1))]
    gradient, hessian = wrapper.compute_mask_derivatives(data, nn.MSELoss())
    np.testing.assert_allclose(gradient, [4, 4])
    np.testing.assert_allclose(hessian, [[2, 2], [2, 2]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    assert wrapper.fit_weights(data, nn.MSELoss(), optimizer, train_epochs=1) == 4
