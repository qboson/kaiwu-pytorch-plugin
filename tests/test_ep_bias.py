"""The EP bias update depends on spin counts, not the order of a batch."""

import pytest
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


@pytest.mark.parametrize("conv", [False, True])
def test_balanced_spins_do_not_move_bias_under_adam(conv):
    """Both phases have six positive and six negative spins at each site."""
    x = torch.tensor([[1.0]] * 6 + [[-1.0]] * 6)
    for rows in (x, x.flip(0), x.view(2, 6).T.reshape(-1, 1)):
        layer = EPConv2d((1, 1, 1), 1, 1) if conv else EPLinear(1, 1)
        with torch.no_grad():
            layer.weight.fill_(0.0625)
        model = EquilibriumPropagation([layer])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss = model.objective(rows, [rows], [-rows], beta=0.125)
        loss.backward()
        optimizer.step()
        assert loss.item() == 1
        assert layer.bias.item() == 0
        assert layer.weight.grad.item() == pytest.approx(16)


def test_shared_conv_bias_counts_position_changes_before_scaling():
    """Two positive flips in channel zero and a negative flip in channel one."""
    layer = EPConv2d((1, 1, 3), 2, 1)
    model = EquilibriumPropagation([layer])
    x = torch.zeros(12, 3)
    free = torch.ones(12, 6)
    free[1, 4] = -1
    nudged = free.clone()
    nudged[0, :2] = -1
    nudged[1, 4] = 1
    with torch.no_grad():
        layer.bias.fill_(0.25)
    loss = model.objective(x, [free], [nudged], beta=0.125)
    loss.backward()
    torch.testing.assert_close(layer.bias.grad, x.new_tensor([4, -2]) / (12 * 0.125))
    assert loss.item() == pytest.approx(0.25 * 2 / (12 * 0.125))


def test_custom_energy_keeps_its_own_bias_dependence():
    """A user-defined energy may use a different function of the bias."""
    class Shifted(EquilibriumPropagation):
        """An energy with a nonlinear bias term."""

        def energy(self, inputs, states):
            return self.layers[0].bias.square() * states[0][:, 0]

    model = Shifted(layer_sizes=(1, 1))
    with torch.no_grad():
        model.layers[0].bias.fill_(3)
    rows = torch.ones(12, 1)
    loss = model.objective(rows, [rows], [-rows], beta=2)
    loss.backward()
    assert loss.item() == -9
    assert model.layers[0].bias.grad.item() == pytest.approx(-6)


def test_instance_bias_override_keeps_its_scale(monkeypatch):
    """Overriding an individual layer's field can change its derivative."""
    layer = EPLinear(1, 1)
    monkeypatch.setattr(layer, "bias_vector", lambda: 2 * layer.bias)
    model = EquilibriumPropagation([layer])
    spins = torch.ones(3, 1)
    model.objective(spins, [spins], [-spins], beta=2).backward()
    assert layer.bias.grad.item() == pytest.approx(2)


def test_balanced_counts_with_scaled_loss_and_small_beta():
    """The batch mean must scale the incoming gradient before division by beta."""
    layer = EPLinear(1, 1)
    layer.weight.requires_grad_(False)
    model = EquilibriumPropagation([layer])
    spins = torch.tensor([[1.0], [-1.0]]).repeat(6, 1)
    loss = model.objective(torch.zeros_like(spins), [spins], [-spins], beta=1e-34)
    (65536 * loss).backward()
    assert layer.bias.grad.item() == 0
