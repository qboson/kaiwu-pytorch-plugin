"""The EP bias update depends on spin counts, not the order of a batch."""

from itertools import product
from types import SimpleNamespace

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


def test_balanced_spin_products_do_not_move_hidden_weights():
    """Enumerate both phases. Two output flips have opposite hidden spins."""
    model = EquilibriumPropagation(layer_sizes=(1, 1, 1))
    hidden, output = model.layers
    with torch.no_grad():
        hidden.weight.fill_(2)
        output.weight.fill_(0.25)
        output.bias.fill_(33 / 128)
    inputs = torch.tensor([[1.0]] * 3 + [[-1.0]] * 17)
    targets = torch.ones_like(inputs)
    targets[[0, -1]] = -1

    sampler = SimpleNamespace(solve=lambda _: list(product((-1, 1), repeat=3)))
    free = model.equilibrate(inputs, sampler)
    nudged = model.equilibrate(inputs, sampler, targets, beta=2)
    torch.testing.assert_close(free, [inputs, torch.ones_like(inputs)])
    torch.testing.assert_close(nudged, [inputs, targets])

    # The two flips contribute +2 and -2 to the weight, but +4 to the bias.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.objective(inputs, free, nudged, beta=2).backward()
    assert output.bias.grad.item() == pytest.approx(0.1)
    assert output.weight.grad.item() == 0
    optimizer.step()
    assert output.weight.item() == 0.25
    # After the bias update, a negative hidden spin should give a negative output.
    prediction = model.equilibrate(inputs[:1].neg(), sampler)
    assert prediction[-1].item() == -1


def test_balanced_spin_products_do_not_move_a_shared_kernel():
    """Two output flips in different images and positions should cancel."""
    hidden = EPConv2d((1, 2, 2), 1, 1)
    output = EPConv2d((1, 2, 2), 1, 1)
    model = EquilibriumPropagation([hidden, output])
    with torch.no_grad():
        hidden.weight.fill_(2)
        output.weight.fill_(0.25)
        output.bias.fill_(33 / 128)
    inputs = -torch.ones(5, 4)
    inputs[0, :3] = 1
    targets = torch.ones_like(inputs)
    targets[0, 0] = targets[-1, -1] = -1

    # Each site is an independent pair of spins. The first field dominates
    # the coupling, and nudging dominates the second field.
    free = [inputs, torch.ones_like(inputs)]
    nudged = [inputs, targets]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.objective(inputs, free, nudged, beta=2).backward()
    assert output.bias.grad.item() == pytest.approx(0.4)
    assert output.weight.grad.item() == 0
    optimizer.step()
    assert output.weight.item() == 0.25
    assert (output.drive(inputs[-1:]) + output.bias_vector() < 0).all()


@pytest.mark.parametrize("conv", [False, True])
def test_balanced_first_layer_does_not_change_a_prediction(conv):
    """The inputs cancel even though every output flips."""
    layer = EPConv2d((1, 1, 1), 1, 1) if conv else EPLinear(1, 1)
    model = EquilibriumPropagation([layer])
    with torch.no_grad():
        layer.weight.fill_(0.25)
        layer.bias.fill_(33 / 128)

    x = torch.tensor([[1.0]] * 5 + [[-1.0]] * 5, requires_grad=True)
    sampler = SimpleNamespace(solve=lambda _: [[1, 1], [-1, 1]])
    free = model.equilibrate(x, sampler)
    nudged = model.equilibrate(x, sampler, -torch.ones_like(x), beta=2)
    torch.testing.assert_close(free[0], torch.ones_like(x))
    torch.testing.assert_close(nudged[0], -torch.ones_like(x))

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = model.objective(x, free, nudged, beta=2)
    assert loss.item() == 33 / 128
    loss.backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.025))
    assert layer.weight.grad.item() == 0
    assert layer.bias.grad.item() == 1
    optimizer.step()
    assert model.equilibrate(x[-1:], sampler)[0].item() == -1


def test_first_layer_correlation_scale_handles_large_and_small_divisors():
    """Neither the input sum nor a scaled zero update should overflow."""
    layer = EPLinear(1, 1)
    model = EquilibriumPropagation([layer])
    with torch.no_grad():
        layer.weight.zero_()
    spins = torch.ones(16, 1)
    large = torch.full_like(spins, 2.0**125)
    loss = model.objective(large, [spins], [-spins], beta=2)
    assert torch.autograd.grad(loss, layer.weight)[0].item() == 2.0**125

    zero = model.objective(torch.zeros_like(spins), [spins], [spins], beta=1e-34)
    assert torch.autograd.grad(65536 * zero, layer.weight)[0].item() == 0

    # The input gradient sums over output units even for a single row.
    wide = EquilibriumPropagation(layer_sizes=(1, 8))
    with torch.no_grad():
        wide.layers[0].weight.fill_(2.0**126)
    features = torch.zeros(1, 1, requires_grad=True)
    state = torch.ones(1, 8)
    loss = wide.objective(features, [state], [-state], beta=16)
    assert loss.item() == 0
    assert torch.autograd.grad(loss, features)[0].item() == 2.0**126


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
def test_balanced_output_flips_do_not_move_upstream_features(conv, frozen):
    """Three flipped spins sum to a zero derivative for the feature encoder."""
    layer = EPConv2d((1, 1, 1), 4, 1) if conv else EPLinear(1, 4)
    model = EquilibriumPropagation([layer]).requires_grad_(not frozen)
    encoder = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        encoder.weight.zero_()
        layer.weight.flatten().copy_(torch.tensor([1 / 8, 3 / 4, 7 / 8, -1 / 4]))
        layer.bias.copy_(torch.tensor([1 / 4, 1 / 4, -1 / 4, 1 / 1024]))

    rows = torch.ones(3, 1)
    inputs = encoder(rows)
    targets = torch.tensor([[-1.0, -1.0, 1.0, 1.0]]).repeat(3, 1)
    sampler = SimpleNamespace(solve=lambda _: list(product((-1, 1), repeat=5)))
    free = model.equilibrate(inputs, sampler)
    nudged = model.equilibrate(inputs, sampler, targets, beta=1)
    torch.testing.assert_close(free[0], torch.tensor([[1.0, 1.0, -1.0, 1.0]]).repeat(3, 1))
    torch.testing.assert_close(nudged[0], targets)

    # Each row contributes 2 * (1/8 + 3/4 - 7/8) before division by three.
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)
    loss = model.objective(inputs, free, nudged, beta=1)
    assert loss.item() == 1.5
    loss.backward()
    assert encoder.weight.grad.item() == 0
    optimizer.step()
    torch.testing.assert_close(model.equilibrate(encoder(rows), sampler), free)
