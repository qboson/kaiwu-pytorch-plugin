"""Regression tests for per-sample QVAE flattening and reconstruction shapes."""

import importlib.util
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from kaiwu.torch_plugin import BoltzmannMachine, QVAE
from kaiwu.torch_plugin.qvae_dist_util import MixtureGeneric


class EnumeratingSampler:
    """Exercise the ordinary BM sampling path without an external solver."""

    def solve(self, matrix):
        spins = np.array(list(product((-1.0, 1.0), repeat=len(matrix) - 1)))
        return np.column_stack([spins, np.ones(len(spins))])


@pytest.fixture(params=["mse", "bernoulli"])
def model(request):
    config = SimpleNamespace(
        num_latent_units=2, loss_type=request.param, dist_beta=2.0,
        kl_beta=0.3, weight_decay=0.01,
    )
    bm = BoltzmannMachine(
        2, quadratic_coef=torch.tensor([[0.0, 0.3], [0.0, 0.0]]),
        linear_bias=torch.tensor([0.2, -0.1]), device=torch.device("cpu"),
    )
    result = QVAE(
        4, None, config, encoder=nn.Linear(4, 2), decoder=nn.Linear(2, 4),
        bm=bm, sampler=EnumeratingSampler(),
    ).eval()
    result.set_dataset_mean(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    return result


def image_batch(batch_size, layout):
    values = torch.linspace(0.1, 0.9, batch_size * 4).reshape(batch_size, 2, 2)
    if layout == "singleton":
        return values.reshape(batch_size, 1, 4)
    if layout == "transposed":
        values = values.transpose(1, 2)
    elif layout == "expanded":
        values = values[:, :1, :].expand(-1, 2, -1)
    if layout != "contiguous":
        assert not values.is_contiguous()
    return values


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "expanded", "singleton"])
def test_forward_energy_and_gradients_match_flattened_samples(model, batch_size, layout):
    """Spatial strides and singleton batches must not change sample boundaries."""
    inputs = image_batch(batch_size, layout).detach().requires_grad_(True)
    flattened = inputs.detach().reshape(batch_size, 4).clone().requires_grad_(True)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        output, posterior, logits, latent = model(inputs)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        expected_output, expected_posterior, expected_logits, expected_latent = model(flattened)

    assert output.shape == (batch_size, 4)
    for actual, expected in [(output, expected_output), (logits, expected_logits),
                             (latent, expected_latent)]:
        torch.testing.assert_close(actual, expected)
    energy = model.energy(inputs)
    assert energy.shape == (batch_size,)
    torch.testing.assert_close(energy, model.energy(flattened))

    loss = model.loss(inputs, output, posterior)
    expected_loss = model.loss(flattened, expected_output, expected_posterior)
    torch.testing.assert_close(loss, expected_loss)
    actual_grads = torch.autograd.grad(loss, (inputs, *model.parameters()))
    expected_grads = torch.autograd.grad(expected_loss, (flattened, *model.parameters()))
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual.reshape_as(expected), expected)


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "expanded", "singleton"])
def test_reconstruction_loss_and_gradient_use_one_target_per_sample(model, batch_size, layout):
    """Check image targets against an independent flattened loss calculation."""
    inputs = image_batch(batch_size, layout).unsqueeze(1)
    targets = inputs.reshape(batch_size, 4)
    output = torch.linspace(-0.8, 1.2, batch_size * 4).reshape(batch_size, 4)
    output.requires_grad_(True)
    posterior = MixtureGeneric(torch.zeros(batch_size, 2), 2.0)
    if model.config.loss_type == "mse":
        expected = F.mse_loss(output, targets, reduction="sum") / batch_size
    else:
        expected = F.binary_cross_entropy_with_logits(
            output, targets, reduction="sum"
        ) / batch_size
    loss = model.loss(inputs, output, posterior)
    torch.testing.assert_close(model.last_recon_loss, expected)
    actual_gradient, = torch.autograd.grad(loss, output, retain_graph=True)
    expected_gradient, = torch.autograd.grad(expected, output)
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("method", ["forward", "energy", "loss"])
@pytest.mark.parametrize("shape", [(), (2, 2), (2, 2, 4)])
def test_invalid_feature_shapes_cannot_be_reinterpreted_as_a_different_batch(model, method, shape):
    """A divisible total size is insufficient when each sample has the wrong width."""
    inputs = torch.zeros(shape)
    with pytest.raises(ValueError, match="input"):
        if method == "loss":
            model.loss(inputs, torch.zeros(2, 4), MixtureGeneric(torch.zeros(2, 2), 2.0))
        else:
            getattr(model, method)(inputs)


@pytest.mark.parametrize("shape", [(1, 4), (3, 1), (3, 1, 4)])
def test_loss_rejects_reconstruction_broadcasting(model, shape):
    """Singleton dimensions must not silently broadcast over samples or features."""
    with pytest.raises(ValueError, match="recon_x"):
        model.loss(
            torch.zeros(3, 4), torch.zeros(shape),
            MixtureGeneric(torch.zeros(3, 2), 2.0),
        )


def test_single_vector_remains_one_sample(model):
    inputs = torch.tensor([0.1, 0.3, 0.6, 0.9])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        output, posterior, _, _ = model(inputs)
    assert output.shape == (1, 4)
    torch.testing.assert_close(model.energy(inputs), model.energy(inputs.unsqueeze(0)))
    torch.testing.assert_close(
        model.loss(inputs, output, posterior),
        model.loss(inputs.unsqueeze(0), output, posterior),
    )


def test_cell_encoder_uses_the_same_per_sample_input_contract(model):
    """The example override shares the core shape handling and inherited loss."""
    path = Path(__file__).resolve().parents[1] / "example/qvae_cell/models.py"
    spec = importlib.util.spec_from_file_location("batch_shape_cell_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cell = module.CellQVAE(
        4, None, model.config, encoder=model.encoder, decoder=model.decoder,
        bm=model.bm, sampler=model.sampler, n_batches=0,
    ).eval()
    cell.set_dataset_mean(model._dataset_mean)
    inputs = image_batch(3, "transposed")
    output, posterior, logits, _ = cell(inputs)
    expected_logits = cell._encode(inputs.reshape(3, 4))[0]
    torch.testing.assert_close(logits, expected_logits)
    torch.testing.assert_close(
        cell.energy(inputs, cell.config.loss_type),
        cell.energy(inputs.reshape(3, 4), cell.config.loss_type),
    )
    assert torch.isfinite(cell.loss(inputs, output, posterior))
    with pytest.raises(ValueError, match="input"):
        cell(torch.zeros(2, 2, 4))
