"""Constructor device placement for supplied and generated BM parameters."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine


MODEL_TYPES = [BoltzmannMachine, RestrictedBoltzmannMachine]
SUPPLIED_PARAMETERS = [
    ("quadratic_coef",),
    ("linear_bias",),
    ("quadratic_coef", "linear_bias"),
]


class DummySampler:
    """Return deterministic spins without a licensed SDK solver."""

    def solve(self, ising_mat):
        return np.ones((2, ising_mat.shape[0]), dtype=np.float32)


def make_model(model_type, supplied, source, **kwargs):
    """Supply either or both parameters, including the partial-init paths."""
    shape = (4, 4) if model_type is BoltzmannMachine else (2, 2)
    parameters = {
        "quadratic_coef": torch.full(shape, 0.25, device=source),
        "linear_bias": torch.full((4,), 0.5, device=source),
    }
    args = (4,) if model_type is BoltzmannMachine else (2, 2)
    return model_type(
        *args, **{name: parameters[name] for name in supplied}, **kwargs
    )


def check_operations(model, supplied, device):
    """Exercise buffers, gradients and the CPU solver/device boundary."""
    assert all(parameter.device == device for parameter in model.parameters())
    for name in supplied:
        expected = 0.25 if name == "quadratic_coef" else 0.5
        torch.testing.assert_close(
            getattr(model, name), torch.full_like(getattr(model, name), expected)
        )
    states = torch.ones(2, 4, device=device)
    energy = model(states)
    assert energy.device == device
    energy.sum().backward()
    assert all(parameter.grad.device == device for parameter in model.parameters())
    assert model.get_ising_matrix().shape == (5, 5)
    samples = model.sample(DummySampler())
    assert samples.device == device
    assert torch.isfinite(model(samples)).all()
    if isinstance(model, RestrictedBoltzmannMachine):
        assert model.get_hidden(states[:, :2]).device == device
        assert model.get_visible(states[:, 2:]).device == device


@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("supplied", SUPPLIED_PARAMETERS)
def test_default_device_falls_back_to_cpu(monkeypatch, model_type, supplied):
    """No CUDA availability must leave a usable model on CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = make_model(model_type, supplied, "cpu")
    assert model.device == torch.device("cpu")
    check_operations(model, supplied, torch.device("cpu"))


@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("supplied", SUPPLIED_PARAMETERS)
def test_explicit_device_applies_to_supplied_parameters(model_type, supplied):
    """Meta detects missed transfers even on CPU-only test workers."""
    model = make_model(model_type, supplied, "cpu", device="meta")
    assert model.device == torch.device("meta")
    assert all(parameter.device.type == "meta" for parameter in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("supplied", SUPPLIED_PARAMETERS)
@pytest.mark.parametrize("target", [None, "cuda", "cpu"])
def test_cross_device_initialization(model_type, supplied, target):
    """CPU weights follow auto/explicit CUDA; CUDA weights follow explicit CPU."""
    source = "cuda" if target == "cpu" else "cpu"
    model = make_model(model_type, supplied, source, device=target)
    device = (
        torch.device("cpu")
        if target == "cpu"
        else torch.device("cuda", torch.cuda.current_device())
    )
    check_operations(model, supplied, device)
