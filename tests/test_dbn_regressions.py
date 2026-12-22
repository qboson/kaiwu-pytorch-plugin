"""Regression coverage for DBN lifecycle, input validation, and precision."""

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch


PLUGIN_ROOT = Path(__file__).resolve().parents[1] / "src" / "kaiwu" / "torch_plugin"
PACKAGE_NAME = "_kaiwu_dbn_campaign"


def _load_dbn_types():
    """Load DBN modules without importing the optional Kaiwu solver SDK."""
    if PACKAGE_NAME not in sys.modules:
        package = types.ModuleType(PACKAGE_NAME)
        package.__path__ = [str(PLUGIN_ROOT)]
        sys.modules[PACKAGE_NAME] = package
        bm_package = types.ModuleType(f"{PACKAGE_NAME}.bm")
        bm_package.__path__ = [str(PLUGIN_ROOT / "bm")]
        sys.modules[bm_package.__name__] = bm_package
    return importlib.import_module(f"{PACKAGE_NAME}.bm.dbn").UnsupervisedDBN, importlib.import_module(
        f"{PACKAGE_NAME}.bm.restricted_boltzmann_machine"
    ).RestrictedBoltzmannMachine


UnsupervisedDBN, RestrictedBoltzmannMachine = _load_dbn_types()
BoltzmannMachine = importlib.import_module(
    f"{PACKAGE_NAME}.bm.full_boltzmann_machine"
).BoltzmannMachine


def test_unbuilt_accessors_are_safe_and_layer_lookup_checks_bounds():
    model = UnsupervisedDBN([3, 2])

    assert model.num_layers == 0
    assert model.output_dim is None
    assert model.get_rbm_layer(0) is None

    model.create_rbm_layer(4)

    assert model.num_layers == 2
    assert model.output_dim == 2
    assert model.get_rbm_layer(0) is model.rbm_layers[0]
    assert model.get_rbm_layer(-1) is model.rbm_layers[-1]
    assert model.get_rbm_layer(-3) is None
    assert model.get_rbm_layer(2) is None
    assert model.get_rbm_layer(1.5) is None


@pytest.mark.parametrize("hidden_sizes", [[], [3, 0], [3, -1], [True, 2], [2.5]])
def test_constructor_rejects_invalid_hidden_layer_sizes(hidden_sizes):
    with pytest.raises(ValueError, match="hidden layer"):
        UnsupervisedDBN(hidden_sizes)


@pytest.mark.parametrize("input_dim", [0, -1, True, 2.5])
def test_create_rejects_invalid_input_dimension(input_dim):
    with pytest.raises(ValueError, match="input_dim"):
        UnsupervisedDBN([2]).create_rbm_layer(input_dim)


def test_forward_preserves_model_dtype_and_checks_feature_shape():
    model = UnsupervisedDBN([2]).to(device="cpu", dtype=torch.float64)
    model.create_rbm_layer(3)
    assert model.device == torch.device("cpu")
    assert model.rbm_layers[0].quadratic_coef.dtype == torch.float64
    model.mark_as_trained()
    data = np.array([[0.1, 0.2, 0.3], [0.8, 0.5, 0.4]], dtype=np.float64)
    rbm = model.rbm_layers[0]
    expected = torch.sigmoid(
        torch.as_tensor(data, dtype=rbm.quadratic_coef.dtype, device=rbm.device)
        @ rbm.quadratic_coef
        + rbm.hidden_bias
    ).detach().numpy()

    actual = model.transform(data)

    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected)
    with pytest.raises(ValueError, match="shape"):
        model.forward(np.ones((2, 4)))
    with pytest.raises(ValueError, match="shape"):
        model.forward(np.ones(3))


def test_forward_propagates_dtype_across_multiple_layers_and_rebuilds():
    model = UnsupervisedDBN([4, 2]).create_rbm_layer(3).to("cpu", dtype=torch.float64)
    model.create_rbm_layer(3)
    model.mark_as_trained()
    data = np.array([[0.2, 0.7, 0.4]], dtype=np.float64)
    expected = torch.as_tensor(data)
    with torch.no_grad():
        for rbm in model.rbm_layers:
            expected = torch.sigmoid(expected @ rbm.quadratic_coef + rbm.hidden_bias)

    actual = model.forward(data)

    assert model.device == torch.device("cpu")
    assert all(rbm.quadratic_coef.dtype == torch.float64 for rbm in model.rbm_layers)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected.numpy())


def test_reconstruction_uses_parameter_dtype_and_validates_layer_index():
    rbm = RestrictedBoltzmannMachine(3, 2, device="cpu").to(dtype=torch.float64)
    data = np.array([[0.1, 0.2, 0.3], [0.8, 0.5, 0.4]], dtype=np.float64)
    data_tensor = torch.as_tensor(
        data, dtype=rbm.quadratic_coef.dtype, device=rbm.device
    )
    hidden = torch.sigmoid(data_tensor @ rbm.quadratic_coef + rbm.hidden_bias)
    expected = torch.sigmoid(hidden @ rbm.quadratic_coef.t() + rbm.visible_bias)

    reconstructed, errors = UnsupervisedDBN.reconstruct_with_rbm(rbm, data)

    assert reconstructed.dtype == np.float64
    assert errors.dtype == np.float64
    np.testing.assert_allclose(reconstructed, expected.detach().numpy())
    with pytest.raises(ValueError, match="shape"):
        UnsupervisedDBN.reconstruct_with_rbm(rbm, np.ones((2, 4)))

    model = UnsupervisedDBN([2]).create_rbm_layer(3)
    with pytest.raises(ValueError, match="out of range"):
        model.reconstruct(data, layer_index=1)
    with pytest.raises(ValueError, match="out of range"):
        model.reconstruct(data, layer_index=-2)
    with pytest.raises(ValueError, match="integer"):
        model.reconstruct(data, layer_index=0.5)


def test_gibbs_sample_matches_independent_bernoulli_conditionals():
    model = BoltzmannMachine(2, device="cpu")
    probabilities = torch.tensor([0.2, 0.7])
    with torch.no_grad():
        model.quadratic_coef.zero_()
        model.linear_bias.copy_(torch.logit(probabilities))

    torch.manual_seed(1701)
    samples = model.gibbs_sample(num_steps=1, num_sample=4096)

    assert samples.shape == (4096, 2)
    assert torch.all((samples == 0) | (samples == 1))
    torch.testing.assert_close(
        samples.mean(dim=0), probabilities, rtol=0, atol=0.025
    )


def test_gibbs_sampling_keeps_conditioned_visible_states_fixed():
    model = BoltzmannMachine(4, device="cpu")
    visible = torch.tensor([[0.0, 1.0], [1.0, 0.0]]).repeat(16, 1)
    torch.manual_seed(1702)

    samples = model.gibbs_sample(num_steps=3, s_visible=visible)

    assert samples.shape == (len(visible), 4)
    torch.testing.assert_close(samples[:, :2], visible, rtol=0, atol=0)
    assert torch.all((samples[:, 2:] == 0) | (samples[:, 2:] == 1))
