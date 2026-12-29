"""Default BM parameters should be allocated on the requested device."""

import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("supply_weights", [False, True])
def test_explicit_cpu_construction_inside_meta_context(restricted, supply_weights):
    """Materialize a CPU model while other modules are being built on meta."""
    shape = (2, 1) if restricted else (3, 3)
    weights = torch.ones(shape, device="cpu") if supply_weights else None
    with torch.device("meta"):
        if restricted:
            model = RestrictedBoltzmannMachine(2, 1, quadratic_coef=weights, device="cpu")
        else:
            model = BoltzmannMachine(3, quadratic_coef=weights, device="cpu")

    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    torch.testing.assert_close(model.linear_bias, torch.zeros(3, device="cpu"))
    if supply_weights:
        torch.testing.assert_close(model.quadratic_coef, weights)
    energy = model(torch.ones(1, 3, device="cpu"))
    assert torch.isfinite(energy).all()
    energy.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize("restricted", [False, True])
def test_cpu_initialization_preserves_seeded_weights_and_rng_state(restricted):
    """Match the original CPU draw and leave the generator at the same position."""
    shape = (2, 1) if restricted else (3, 3)
    generator = torch.Generator(device="cpu").manual_seed(1234)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.set_rng_state(generator.get_state())
        expected = torch.randn(shape, device="cpu", generator=generator) * 0.01
        if restricted:
            model = RestrictedBoltzmannMachine(2, 1, device="cpu")
        else:
            model = BoltzmannMachine(3, device="cpu")

        torch.testing.assert_close(model.quadratic_coef, expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), generator.get_state())
