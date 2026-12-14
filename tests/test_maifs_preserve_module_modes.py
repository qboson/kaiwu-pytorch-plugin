"""Mask derivatives must preserve mixed submodule training modes."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


@pytest.mark.parametrize("fail", [False, True])
def test_mask_derivatives_restore_individual_module_modes(fail):
    model = nn.Sequential(nn.BatchNorm1d(2), nn.Dropout(), nn.Linear(2, 1))
    wrapper = FeatureSelectionWrapper(model, feature_dim=2)
    wrapper.train()
    model[0].eval()
    model[2].weight.requires_grad_(False)
    modes_before = [module.training for module in wrapper.modules()]
    grad_before = [param.requires_grad for param in model.parameters()]
    inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    targets = torch.tensor([[0.0], [1.0]])

    def loss_fn(output, target):
        if fail:
            raise RuntimeError("test failure")
        return nn.functional.mse_loss(output, target)

    if fail:
        with pytest.raises(RuntimeError, match="test failure"):
            wrapper.compute_mask_derivatives([(inputs, targets)], loss_fn)
    else:
        wrapper.compute_mask_derivatives([(inputs, targets)], loss_fn)

    assert [module.training for module in wrapper.modules()] == modes_before
    assert [param.requires_grad for param in model.parameters()] == grad_before


def test_mask_derivatives_restore_shared_child_mode():
    class SharedModel(nn.Module):
        def __init__(self):
            super().__init__()
            shared = nn.BatchNorm1d(2)
            self.first = nn.Sequential(shared)
            self.second = nn.Sequential(shared)
            self.output = nn.Linear(2, 1)

        def forward(self, inputs):
            return self.output(self.first(inputs) + self.second(inputs))

    model = SharedModel()
    wrapper = FeatureSelectionWrapper(model, feature_dim=2)
    wrapper.train()
    model.second.eval()
    model.first[0].train()
    modes_before = [module.training for module in wrapper.modules()]
    wrapper.compute_mask_derivatives(
        [(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.zeros(2, 1))],
        nn.functional.mse_loss,
    )
    assert [module.training for module in wrapper.modules()] == modes_before
