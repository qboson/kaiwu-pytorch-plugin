"""CPU regressions for the feature-wise training statistics in QVAE MNIST."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

EXAMPLE_ROOT = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"


@pytest.fixture
def example(monkeypatch):
    """Use the real trainer and model without plotting, downloads, or SDK solves."""
    for module_name in ("pandas", "matplotlib", "seaborn", "tqdm"):
        pytest.importorskip(module_name)
    monkeypatch.syspath_prepend(str(EXAMPLE_ROOT))
    helpers = SimpleNamespace(plot_MNIST_output=None, t_SNE=None, create_tsne_animation=None)
    loader = SimpleNamespace(loadMNIST=None)
    with patch.dict(sys.modules, {"utils.helpers": helpers, "utils.loadMNIST": loader}):
        # The examples use short absolute import names. Isolate this import
        # from other examples even when they are tested in the same process.
        for name in tuple(sys.modules):
            if name.split(".", 1)[0] in {"model", "trainer", "utils"} and name not in (
                "utils.helpers", "utils.loadMNIST"
            ):
                del sys.modules[name]
        module = importlib.import_module("trainer.trainer")
    monkeypatch.setattr(module.QVAE, "_create_sampler", lambda *_args, **_kwargs: object())
    return module


@pytest.fixture
def rows():
    """Nonuniform feature frequencies with five rows and a short last batch."""
    return torch.tensor([
        [0.0, 0.125, 0.5, 1.0],
        [0.0, 0.375, 0.75, 1.0],
        [0.0, 0.625, 0.75, 1.0],
        [0.0, 0.875, 1.0, 1.0],
        [0.0, 0.5, 0.5, 1.0],
    ])


def _trainer(example, directory, values=None):
    """Construct the example with a tiny model and three rows per batch."""
    config = example.Config(
        "QVAE", output_dir=str(directory), use_cuda=False, batch_size=3,
        num_latent_units=4, encoder_hidden_nodes=[4], decoder_hidden_nodes=[4],
    )
    if values is None:
        return example.Trainer(config)
    train_data = values.numpy(), np.zeros(len(values), dtype=np.int64)
    test_data = np.ones((2, *values.shape[1:]), dtype=np.float32), np.zeros(2, dtype=np.int64)
    return example.Trainer(config, custom_train_data=train_data, custom_test_data=test_data)


@pytest.mark.parametrize("sample_shape", [(4,), (1, 2, 2)])
def test_custom_dataset_mean_weights_samples_and_flattens_images(
    example, rows, tmp_path, sample_shape
):
    trainer = _trainer(example, tmp_path, rows.reshape(5, *sample_shape))
    trainer._setup_data()
    torch.testing.assert_close(trainer.dataset_mean, torch.tensor([0.0, 0.5, 0.7, 1.0]))


def test_dataset_mean_tracks_the_selected_training_subset(example, rows, monkeypatch, tmp_path):
    dataset = TensorDataset(rows, torch.zeros(len(rows), dtype=torch.long))
    indices = [1, 3, 4]
    train_loader = DataLoader(Subset(dataset, indices), batch_size=2)
    test_loader = DataLoader(Subset(dataset, [0, 2]), batch_size=2)
    monkeypatch.setattr(example, "loadMNIST", lambda **_kwargs: (train_loader, test_loader))
    trainer = _trainer(example, tmp_path)

    trainer._setup_data()

    torch.testing.assert_close(trainer.dataset_mean, rows[indices].mean(dim=0))


def test_bernoulli_centering_and_bias_use_feature_means(example, rows, tmp_path):
    trainer = _trainer(example, tmp_path, rows)
    trainer._setup_data()
    model = trainer._create_model()
    trainer._setup_tuner()

    expected = torch.tensor([0.0, 0.5, 0.7, 1.0])
    torch.testing.assert_close(model.get_extra_state(), expected)
    torch.testing.assert_close(model._train_bias, torch.logit(expected.clamp(0.001, 0.999)))

    centered = []
    def record_encoder_input(_layer, args):
        centered.append(args[0])

    with model.encoder.register_forward_pre_hook(record_encoder_input):
        model(rows[:2])
    torch.testing.assert_close(centered[0], rows[:2] - expected)


def test_shared_config_gives_models_independent_activation_modes(example, rows, tmp_path):
    """Evaluating one run must not turn off dropout in another run."""
    first = _trainer(example, tmp_path, rows)
    first.config.activation_fct = torch.nn.Dropout(p=1.0)
    second = example.Trainer(first.config, first.custom_train_data, first.custom_test_data)
    first._setup_data()
    second._setup_data()
    training = first._create_model().train()
    evaluating = second._create_model()
    with torch.no_grad():
        for layer in training.encoder._layers:
            torch.nn.init.eye_(layer.weight)
            layer.bias.zero_()
        expected = torch.zeros_like(rows)
        torch.testing.assert_close(training.encoder(rows), expected)
        evaluating.eval()
        torch.testing.assert_close(training.encoder(rows), expected)
    assert training.encoder._activation_fct is training.decoder._activation_fct
    assert first.config.activation_fct.training
