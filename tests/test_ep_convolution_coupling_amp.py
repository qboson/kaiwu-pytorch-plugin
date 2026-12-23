"""AMP should not quantize internal EP convolution couplings."""

import numpy as np
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


def test_coupling_is_exact_and_differentiable_under_amp():
    conv = EPConv2d((1, 3, 3), out_channels=2, kernel_size=2)
    reference = conv.coupling()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = conv.coupling()
        assert torch.is_autocast_enabled("cpu")
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(conv.weight.grad, torch.full_like(conv.weight, 4))


def test_internal_conv_preserves_the_lower_energy_output_spin():
    first = EPLinear(1, 1)
    conv = EPConv2d((1, 1, 1), out_channels=1, kernel_size=1)
    with torch.no_grad():
        first.weight.zero_()
        first.bias.fill_(2.)
        conv.weight.fill_(1.001)
        conv.bias.fill_(-1.0005)
    model = EquilibriumPropagation([first, conv])

    class Candidates:
        def solve(self, matrix):
            return np.array([[1., -1., 1.], [1., 1., 1.]])

    x = torch.zeros(1, 1)
    reference = model.equilibrate(x, Candidates())
    assert reference[-1].item() == 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model.equilibrate(x, Candidates())
    torch.testing.assert_close(actual, reference)
