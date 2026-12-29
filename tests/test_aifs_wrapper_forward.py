"""The mask objective must describe the same predictor used for training."""

from itertools import product

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from kaiwu.torch_plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("stage", ["input", "output"])
def test_mask_derivatives_follow_wrapper_hooks(stage):
    """A channel calibration changes the exact quadratic and its best binary mask."""
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=2).double()
    scale = torch.tensor([5.0, 1.0], dtype=torch.float64)
    if stage == "input":
        selector.register_forward_pre_hook(lambda _module, args: (args[0] * scale,))
    else:
        selector.register_forward_hook(lambda _module, _args, output: output * scale)

    values = torch.tensor([[1.0, 3.0]], dtype=torch.float64)
    data = [(values, values)]
    hard_mask = selector.mask
    gradient, hessian = selector.compute_mask_derivatives(data, nn.MSELoss())

    # At (1, 1), L = ((5 m0 - 1)^2 + (3 m1 - 3)^2) / 2.
    np.testing.assert_allclose(gradient, [20, 0])
    np.testing.assert_allclose(hessian, np.diag([25, 9]))
    assert selector.mask is hard_mask
    assert not hard_mask.requires_grad
    torch.testing.assert_close(hard_mask, torch.ones_like(hard_mask))
    np.testing.assert_array_equal(selector.update_mask(data, nn.MSELoss()), [0, 1])


class CalibratedSelector(FeatureSelectionWrapper):
    """Apply calibration after the base model in both training and evaluation."""

    def forward(self, input_feature):
        """Rescale the first output channel."""
        output = super().forward(input_feature)
        return output * output.new_tensor([5.0, 1.0])


def test_periodic_mask_update_uses_overridden_forward():
    """Check the actual post-SGD loss for every possible mask."""
    model = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2, dtype=torch.float64))
    selector = CalibratedSelector(model, feature_dim=2, mask_update_epochs=1).double()
    values = torch.tensor([[1.0, 3.0]], dtype=torch.float64)
    optimizer = torch.optim.SGD(selector.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    loss = selector.fit_weights([(values, values)], loss_fn, optimizer)
    assert loss == pytest.approx(8)
    chosen = tuple(selector.get_support().astype(int))
    losses = {}
    with torch.no_grad():
        for bits in product((0, 1), repeat=2):
            selector.mask.copy_(selector.mask.new_tensor(bits))
            losses[bits] = loss_fn(selector(values), values).item()
    assert min(losses, key=losses.get) == (0, 1)
    assert losses[chosen] == pytest.approx(min(losses.values()))


def test_failing_wrapper_hook_restores_registered_mask_and_parameters():
    """No soft mask may persist after a failed forward."""
    model = nn.Linear(2, 1)
    model.bias.requires_grad_(False)
    selector = FeatureSelectionWrapper(model, feature_dim=2)
    hard_mask = selector.mask
    hard_mask[0] = 0
    saved = {name: value.clone() for name, value in selector.state_dict().items()}

    def fail(_module, _args, _output):
        raise RuntimeError("calibration failed")

    selector.register_forward_hook(fail)
    with pytest.raises(RuntimeError, match="calibration failed"):
        selector.compute_mask_derivatives([(torch.ones(1, 2), torch.ones(1, 1))], nn.MSELoss())

    assert selector.mask is hard_mask
    assert not hard_mask.requires_grad
    assert selector.training and model.training
    assert model.weight.requires_grad and not model.bias.requires_grad
    torch.testing.assert_close(selector.state_dict(), saved)


def test_checkpoint_replays_forward_with_the_same_mask():
    """Activation recomputation must still see the differentiable mask."""

    class CheckpointedSelector(FeatureSelectionWrapper):
        """Checkpoint the entire masked predictor."""

        def forward(self, input_feature):
            """Rescale both outputs after the checkpointed call."""
            return 2 * checkpoint(super().forward, input_feature, use_reentrant=False)

    selector = CheckpointedSelector(nn.Identity(), feature_dim=2)
    hard_mask = selector.mask
    values = torch.tensor([[2.0, 3.0]])
    data = [(values, torch.zeros_like(values))]
    gradient, hessian = selector.compute_mask_derivatives(data, nn.MSELoss())

    # L = ((4 m0)^2 + (6 m1)^2) / 2 at (1, 1).
    np.testing.assert_array_equal(gradient, [16, 36])
    np.testing.assert_array_equal(hessian, np.diag([16, 36]))
    assert selector.mask is hard_mask and not hard_mask.requires_grad
