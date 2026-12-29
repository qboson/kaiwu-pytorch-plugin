"""Regression tests for EP correlation differences under autocast."""

import pytest
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


@pytest.mark.parametrize("conv", [False, True], ids=["linear", "conv2d"])
def test_autocast_preserves_single_spin_update(conv):
    """Only the last row changes spin, so its input determines the entire update."""
    layer = EPConv2d((1, 2, 2), 1, 2) if conv else EPLinear(4, 1)
    model = EquilibriumPropagation([layer])
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.fill_(0.5)
    inputs = torch.ones(20, 4)
    inputs[-1, 0] = 1 / 256
    free = torch.ones(20, 1)
    nudged = free.clone()
    nudged[-1] = -1
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model.objective(inputs, [free], [nudged], beta=2.0)
        assert torch.is_autocast_enabled("cpu")
    loss.backward()

    expected = inputs[-1].reshape_as(layer.weight) / len(inputs)
    torch.testing.assert_close(loss, torch.tensor(0.025))
    torch.testing.assert_close(layer.weight.grad, expected, atol=1e-7, rtol=1e-6)
    optimizer.step()
    torch.testing.assert_close(layer.weight, -0.5 * expected, atol=1e-7, rtol=1e-6)


def test_autocast_accepts_mixed_precision_inputs():
    """The caller's autocast still reconciles BF16 inputs and FP32 weights."""
    model = EquilibriumPropagation(layer_sizes=[2, 1])
    inputs = torch.ones(1, 2, dtype=torch.bfloat16)
    state = torch.ones(1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model.objective(inputs, [state], [-state], beta=2.0)
    loss.backward()
    torch.testing.assert_close(model.layers[0].weight.grad, torch.ones(2, 1))


def test_custom_drive_retains_autocast():
    """An overridden drive controls its own precision."""
    class CustomLinear(EPLinear):
        """Require the caller precision policy."""

        def drive(self, previous):
            assert torch.is_autocast_enabled("cpu")
            return super().drive(previous)

    model = EquilibriumPropagation([CustomLinear(2, 1)])
    state = torch.ones(1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.objective(torch.ones(1, 2), [state], [-state], beta=2.0)


def test_objective_supports_meta_tensors():
    """Shape inference works on devices without an autocast dispatch key."""
    model = EquilibriumPropagation(layer_sizes=[2, 1], device="meta")
    state = torch.ones(1, 1, device="meta")
    loss = model.objective(torch.ones(1, 2, device="meta"), [state], [-state], beta=2.0)
    assert loss.is_meta and loss.ndim == 0


def test_custom_energy_retains_autocast():
    """An energy override may rely on autocast even for built-in layers."""
    class CustomEnergy(EquilibriumPropagation):
        """Require autocast for each phase."""

        def energy(self, inputs, states):
            assert torch.is_autocast_enabled("cpu")
            return super().energy(inputs, states)

    model = CustomEnergy(layer_sizes=[2, 1])
    state = torch.ones(1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.objective(torch.ones(1, 2), [state], [-state], beta=2.0)


@pytest.mark.parametrize("low_phase", ["free", "nudged"])
def test_mixed_hidden_spins_keep_autocast(low_phase):
    """A BF16 hidden spin needs autocast to drive the next FP32 layer."""
    model = EquilibriumPropagation(layer_sizes=[1, 1, 1])
    state = torch.ones(1, 1)
    free = [state, state]
    nudged = [state, -state]
    phases = {"free": free, "nudged": nudged}
    phases[low_phase][0] = state.bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model.objective(state, free, nudged, beta=2.0)
    loss.backward()
    torch.testing.assert_close(model.layers[1].weight.grad, state)
