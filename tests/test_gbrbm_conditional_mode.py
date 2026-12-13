"""Deterministic GBRBM conditionals must minimize energy near a tie."""

import pytest
import torch

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("dtype, magnitude", [(torch.float16, 1e-4), (torch.float32, 1e-8)])
@pytest.mark.parametrize("visible", [True, False])
def test_mode_uses_unrounded_field(dtype, magnitude, visible):
    bias = torch.tensor([-magnitude, 0, magnitude], dtype=dtype)
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1 if visible else 3, 3 if visible else 1, is_visible_gaussian=visible,
        device=torch.device("cpu"), dtype=dtype, quadratic_coef=torch.zeros(1, 3),
        linear_bias=bias,
    )
    with torch.no_grad():
        model.mu.zero_()
    gaussian = torch.zeros(2, 1, dtype=dtype)
    probabilities = model.infer_from_gaussian(gaussian, binarize=False, no_random=True)
    torch.testing.assert_close(probabilities[:, 1:], bias.sigmoid().expand(2, 3))
    state = model.infer_from_gaussian(gaussian, no_random=True)
    expected = torch.tensor([[0, 0, 1, 1]], dtype=dtype).expand(2, 4)
    torch.testing.assert_close(state, expected)
    alternative = state.clone()
    alternative[:, 1] = 1
    assert torch.all(model.energy(state) < model.energy(alternative))
