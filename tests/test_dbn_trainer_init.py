"""Regression tests for example/dbn_digits DBNTrainer deferred init and loss reporting."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.dbn import UnsupervisedDBN


TRAINER_PATH = (
    Path(__file__).resolve().parents[1] / "example" / "dbn_digits" / "dbn_trainer.py"
)


@pytest.fixture
def dbn_trainer_module():
    """Load example/dbn_digits/dbn_trainer.py directly."""
    spec = importlib.util.spec_from_file_location("dbn_digits_trainer", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _OfflineSpinSampler:
    """Deterministic license-free sampler returning valid +/-1 spin rows."""

    def solve(self, ising_mat):
        width = ising_mat.shape[0]
        row_a = np.ones(width, dtype=np.int8)
        row_b = np.where(np.arange(width) % 2 == 0, 1, -1).astype(np.int8)
        return np.stack([row_a, row_b])


def test_train_initializes_uninitialized_dbn_and_trains_all_layers(dbn_trainer_module):
    rng = np.random.default_rng(0)
    data = rng.uniform(0.0, 1.0, size=(12, 8)).astype(np.float32)

    dbn = UnsupervisedDBN(hidden_layers_structure=[6, 4])
    assert dbn.rbm_layers is None

    trainer = dbn_trainer_module.DBNTrainer(
        learning_rate_rbm=0.05,
        n_epochs_rbm=1,
        batch_size=4,
        verbose=False,
        shuffle=False,
        random_state=42,
    )
    trainer.sampler = _OfflineSpinSampler()

    trained = trainer.train(dbn, data)

    assert trained is dbn
    assert dbn.rbm_layers is not None
    assert dbn.num_layers == 2
    assert dbn.get_rbm_layer(0).num_visible == 8
    assert dbn.get_rbm_layer(0).num_hidden == 6
    assert dbn.get_rbm_layer(1).num_visible == 6
    assert dbn.get_rbm_layer(1).num_hidden == 4
    assert dbn._is_trained is True  # pylint: disable=protected-access

    features = dbn.transform(data)
    assert features.shape == (12, 4)
    assert np.all(np.isfinite(features))


def test_train_preserves_preinitialized_dbn_layers(dbn_trainer_module):
    rng = np.random.default_rng(1)
    data = rng.uniform(0.0, 1.0, size=(8, 6)).astype(np.float32)

    dbn = UnsupervisedDBN(hidden_layers_structure=[5, 3])
    dbn.create_rbm_layer(6)
    original_layers = [dbn.get_rbm_layer(0), dbn.get_rbm_layer(1)]

    trainer = dbn_trainer_module.DBNTrainer(
        learning_rate_rbm=0.01,
        n_epochs_rbm=1,
        batch_size=4,
        verbose=False,
        shuffle=False,
    )
    trainer.sampler = _OfflineSpinSampler()

    trainer.train(dbn, data)

    assert dbn.get_rbm_layer(0) is original_layers[0]
    assert dbn.get_rbm_layer(1) is original_layers[1]


def test_running_average_loss_and_layer_output_shape_logging(
    dbn_trainer_module, monkeypatch, capsys
):
    data = np.ones((12, 8), dtype=np.float32)
    dbn = UnsupervisedDBN(hidden_layers_structure=[5])

    trainer = dbn_trainer_module.DBNTrainer(
        learning_rate_rbm=0.01,
        n_epochs_rbm=1,
        batch_size=2,  # 6 batches
        verbose=True,
        shuffle=False,
    )
    trainer.sampler = _OfflineSpinSampler()

    batch_losses = iter([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    monkeypatch.setattr(
        trainer,
        "_train_batch",
        lambda rbm, optimizer, batch_x: torch.tensor(next(batch_losses)),
    )

    trainer.train(dbn, data)
    output = capsys.readouterr().out

    # Iteration 1 running average must be 10 / 1 = 10.0, not 10 / 6 = 1.666667.
    assert "Iteration 1, Average Loss: 10.000000" in output
    # Iteration 6 running average over all 6 batches is (10+20+30+40+50+60)/6 = 35.0.
    assert "Iteration 6, Average Loss: 35.000000" in output
    assert "Layer 1, Epoch 1: Loss 35.000000" in output
    assert "Average Loss: 35.000000" in output
    # Layer 1 output shape is (12, 5), not the input shape (12, 8).
    assert "Output shape after layer 1: (12, 5)" in output
    assert "Output shape after layer 1: torch.Size([12, 8])" not in output


def test_drop_last_zero_batch_epoch_does_not_raise_unbound_local_error(
    dbn_trainer_module, capsys
):
    data = np.ones((6, 8), dtype=np.float32)
    dbn = UnsupervisedDBN(hidden_layers_structure=[4])

    trainer = dbn_trainer_module.DBNTrainer(
        learning_rate_rbm=0.01,
        n_epochs_rbm=1,
        batch_size=16,  # Larger than dataset size with drop_last=True -> 0 batches.
        verbose=True,
        shuffle=False,
        drop_last=True,
    )
    trainer.sampler = _OfflineSpinSampler()

    trained = trainer.train(dbn, data)
    output = capsys.readouterr().out

    assert trained is dbn
    assert "Layer 1, Epoch 1: Loss 0.000000" in output
    assert "Output shape after layer 1: (6, 4)" in output
    assert dbn.transform(data).shape == (6, 4)


def test_dbn_pretrainer_fit_and_transform_end_to_end(dbn_trainer_module):
    rng = np.random.default_rng(7)
    data = rng.uniform(0.0, 1.0, size=(10, 6)).astype(np.float32)

    pretrainer = dbn_trainer_module.DBNPretrainer(
        hidden_layers_structure=[4, 3],
        learning_rate_rbm=0.05,
        n_epochs_rbm=1,
        batch_size=5,
        verbose=False,
        shuffle=False,
        random_state=123,
    )
    pretrainer._trainer.sampler = _OfflineSpinSampler()  # pylint: disable=protected-access

    fitted = pretrainer.fit(data)
    assert fitted is pretrainer
    transformed = pretrainer.transform(data)
    assert transformed.shape == (10, 3)
    assert np.all(np.isfinite(transformed))
