"""Check the hard latent decisions used for QVAE energy scoring."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.bm.restricted_boltzmann_machine import RestrictedBoltzmannMachine
from kaiwu.torch_plugin.quantum_ai.qvae import QVAE


def make_model(loss_type):
    """Use logits (x0 - x1, x1) and energy -2 * bit0 + bit1."""
    encoder = nn.Linear(2, 2, bias=False)
    prior = RestrictedBoltzmannMachine(1, 1, device="cpu")
    with torch.no_grad():
        encoder.weight.copy_(torch.tensor([[1.0, -1.0], [0.0, 1.0]]))
        prior.quadratic_coef.zero_()
        prior.linear_bias.copy_(torch.tensor([2.0, -1.0]))
    config = SimpleNamespace(
        num_latent_units=2, loss_type=loss_type, dist_beta=1.0, kl_beta=1.0, weight_decay=0.0
    )
    model = QVAE(
        2, None, config, encoder=encoder, decoder=nn.Identity(), bm=prior, sampler=object()
    )
    if loss_type == "bernoulli":
        model.set_dataset_mean(0.25)
    return model.eval()


@pytest.mark.parametrize("loss_type", ["mse", "bernoulli"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_energy_preserves_hard_decisions_and_prior_gradients(loss_type, dtype):
    """Rounding a positive logit to zero reverses the first two scores."""
    model = make_model(loss_type)
    model.encoder.register_buffer("steps", torch.tensor(0))
    delta = 2.0 ** -13
    inputs = torch.tensor([[0.75 + delta, 0.75], [0.0, 0.0], [0.75 - delta, 0.75]])
    expected = torch.tensor([-1.0, 0.0, 1.0])
    torch.testing.assert_close(model.energy(inputs), expected)
    with torch.autocast("cpu", dtype=dtype):
        scores = model.energy(inputs)
        with torch.no_grad():
            evaluation = model.energy(inputs)
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == dtype
    torch.testing.assert_close(scores.float(), expected)
    torch.testing.assert_close(evaluation.float(), expected)
    assert not evaluation.requires_grad
    scores.sum().backward()
    torch.testing.assert_close(model.bm.linear_bias.grad, torch.tensor([-1.0, -2.0]))
    torch.testing.assert_close(model.bm.quadratic_coef.grad, torch.tensor([[-1.0]]))
    assert model.encoder.weight.grad is None


@pytest.mark.parametrize("low_precision", ["input", "encoder", "second_layer"])
def test_energy_keeps_autocast_for_mixed_inputs(low_precision):
    """An explicitly mixed linear operation still requires autocast."""
    model = make_model("mse")
    inputs = torch.tensor([[0.75, 0.25]])
    if low_precision == "input":
        inputs = inputs.bfloat16()
    elif low_precision == "encoder":
        model.encoder.bfloat16()
    else:
        layer = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        nn.init.eye_(layer.weight)
        model.encoder = nn.Sequential(model.encoder, layer)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(model.energy(inputs).float(), torch.tensor([-1.0]))


class BufferedEncoder(nn.Module):
    """A fixed projection with no trainable parameters."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.eye(2, dtype=torch.bfloat16))

    def forward(self, inputs):
        """Project using the registered low-precision buffer."""
        return nn.functional.linear(inputs, self.weight)


def test_energy_respects_low_precision_encoder_buffer():
    """Buffer-only encoders may also need autocast to accept FP32 inputs."""
    model = make_model("mse")
    model.encoder = BufferedEncoder()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scores = model.energy(torch.tensor([[1.0, 0.0]]))
    torch.testing.assert_close(scores.float(), torch.tensor([-2.0]))
