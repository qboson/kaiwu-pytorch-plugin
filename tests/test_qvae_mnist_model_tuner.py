"""Regression tests for example/qvae_mnist ModelTuner loss aggregation and MSE test output."""

import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


EXAMPLE_ROOT = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"


@pytest.fixture
def model_tuner_module(monkeypatch):
    """Load model_tuner.py directly without triggering optional torchvision imports."""
    monkeypatch.syspath_prepend(str(EXAMPLE_ROOT))
    prefixes = ("utils", "model")
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            monkeypatch.delitem(sys.modules, name)
    spec = importlib.util.spec_from_file_location(
        "qvae_mnist_model_tuner", EXAMPLE_ROOT / "trainer" / "model_tuner.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _PerSampleLossQVAE(nn.Module):
    """Minimal QVAE stand-in whose per-sample loss equals input[:, 0] + param."""

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.vae_weight = nn.Parameter(torch.tensor(0.0))
        self.bm_weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor):
        # Return raw logits that intentionally span negative and > 1 continuous values.
        output_logits = x * 2.5 - 1.0 + self.vae_weight * 0.0
        q = torch.ones((x.shape[0], 2), device=x.device)
        return output_logits, None, q, q

    def loss(self, x: torch.Tensor, output_logits: torch.Tensor, posterior):
        # Batch mean of per-sample losses, matching kaiwu.torch_plugin.QVAE.loss().
        return (x[:, 0] + self.vae_weight).mean()

    def bm_loss(self, q: torch.Tensor, weight_decay: float = 0.0):
        # Constant per-sample BM objective value of 5.0 + bm_weight.
        return 5.0 + self.bm_weight + 0.0 * q.mean()


def _make_loader(values: list[float], batch_size: int, drop_last: bool = False):
    x = torch.tensor([[v, -v] for v in values], dtype=torch.float32)
    y = torch.zeros(len(values), dtype=torch.long)
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=False,
        drop_last=drop_last,
    )


def test_train_aggregates_sample_weighted_mean_across_uneven_batches_and_logs_batch_mean(
    model_tuner_module, caplog
):
    # 5 samples: batch 0 has 3 samples with mean 10.0, batch 1 has 2 samples with mean 20.0.
    # Exact dataset mean = (3 * 10 + 2 * 20) / 5 = 14.0.
    config = SimpleNamespace(type="QVAE", loss_type="bernoulli")
    model = _PerSampleLossQVAE(config)
    # Zero lr keeps parameter constant across batches so exact closed-form average holds.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    loader = _make_loader([10.0, 10.0, 10.0, 20.0, 20.0], batch_size=3)

    tuner = model_tuner_module.ModelTuner(config=config)
    tuner.register_model(model)
    tuner.register_optimiser(optimizer)
    tuner.register_dataLoaders(loader, loader)

    prev_level = model_tuner_module.logger.level
    model_tuner_module.logger.setLevel(logging.INFO)
    try:
        with caplog.at_level(logging.INFO, logger=model_tuner_module.logger.name):
            train_loss = tuner.train(epoch=1)
    finally:
        model_tuner_module.logger.setLevel(prev_level)

    assert train_loss == pytest.approx(14.0, rel=1e-6)
    # Batch 0 log must report batch mean 10.000000, not 10.0 / 3 = 3.333333.
    batch_logs = [rec.getMessage() for rec in caplog.records if "Train Epoch: 1" in rec.getMessage()]
    assert len(batch_logs) == 1
    assert "Loss: 10.000000" in batch_logs[0]
    assert "[3/5" in batch_logs[0]


def test_train_two_optimisers_sample_weighted_and_respects_drop_last(model_tuner_module):
    # 5 samples with batch_size=3 and drop_last=True -> only batch 0 (3 samples) is processed.
    # Batch 0 VAE loss = 4.0, BM loss = 5.0 -> total batch loss = 9.0.
    config = SimpleNamespace(type="QVAE", loss_type="mse", weight_decay=0.0)
    model = _PerSampleLossQVAE(config)
    vae_opt = torch.optim.SGD([model.vae_weight], lr=0.0)
    bm_opt = torch.optim.SGD([model.bm_weight], lr=0.0)
    loader = _make_loader([4.0, 4.0, 4.0, 100.0, 100.0], batch_size=3, drop_last=True)

    tuner = model_tuner_module.ModelTuner(config=config)
    tuner.register_model(model)
    tuner.register_two_optimisers(vae_opt, bm_opt)
    tuner.register_dataLoaders(loader, loader)

    train_loss = tuner.train(epoch=1)
    assert train_loss == pytest.approx(9.0, rel=1e-6)


def test_test_aggregates_sample_weighted_mean_and_respects_loss_type(model_tuner_module):
    # 5 samples: batch 0 has 3 samples with mean 2.0, batch 1 has 2 samples with mean 7.0.
    # Exact test mean = (3 * 2 + 2 * 7) / 5 = 4.0.
    loader = _make_loader([2.0, 2.0, 2.0, 7.0, 7.0], batch_size=3)

    # 1. MSE mode: outputData must preserve raw continuous logits (not squashed by sigmoid).
    mse_cfg = SimpleNamespace(type="QVAE", loss_type="mse")
    mse_model = _PerSampleLossQVAE(mse_cfg)
    tuner_mse = model_tuner_module.ModelTuner(config=mse_cfg)
    tuner_mse.register_model(mse_model)
    tuner_mse.register_dataLoaders(loader, loader)

    mse_loss, mse_input, mse_output, _ = tuner_mse.test()
    assert isinstance(mse_loss, float)
    assert mse_loss == pytest.approx(4.0, rel=1e-6)
    expected_logits = mse_input * 2.5 - 1.0
    torch.testing.assert_close(mse_output, expected_logits)
    assert mse_output.max().item() > 1.0
    assert mse_output.min().item() < 0.0

    # 2. Bernoulli mode: outputData applies sigmoid to logits.
    bern_cfg = SimpleNamespace(type="QVAE", loss_type="bernoulli")
    bern_model = _PerSampleLossQVAE(bern_cfg)
    tuner_bern = model_tuner_module.ModelTuner(config=bern_cfg)
    tuner_bern.register_model(bern_model)
    tuner_bern.register_dataLoaders(loader, loader)

    bern_loss, bern_input, bern_output, _ = tuner_bern.test()
    assert bern_loss == pytest.approx(4.0, rel=1e-6)
    torch.testing.assert_close(bern_output, torch.sigmoid(bern_input * 2.5 - 1.0))


def test_test_falls_back_to_model_config_loss_type_and_rejects_invalid(
    model_tuner_module,
):
    loader = _make_loader([3.0, 3.0], batch_size=2)

    # Tuner config omits loss_type, model.config supplies "mse".
    model_cfg = SimpleNamespace(loss_type="mse")
    tuner_cfg = SimpleNamespace(type="QVAE")
    model = _PerSampleLossQVAE(model_cfg)
    tuner = model_tuner_module.ModelTuner(config=tuner_cfg)
    tuner.register_model(model)
    tuner.register_dataLoaders(loader, loader)

    loss, inp, out, _ = tuner.test()
    assert loss == pytest.approx(3.0, rel=1e-6)
    torch.testing.assert_close(out, inp * 2.5 - 1.0)

    # Unsupported loss_type raises a clear ValueError before iterating.
    bad_cfg = SimpleNamespace(type="QVAE", loss_type="poisson")
    tuner_bad = model_tuner_module.ModelTuner(config=bad_cfg)
    tuner_bad.register_model(_PerSampleLossQVAE(bad_cfg))
    tuner_bad.register_dataLoaders(loader, loader)
    with pytest.raises(ValueError, match="Unsupported loss type: poisson"):
        tuner_bad.test()


def test_empty_loaders_raise_value_error(model_tuner_module):
    config = SimpleNamespace(type="QVAE", loss_type="bernoulli")
    model = _PerSampleLossQVAE(config)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    empty_loader = DataLoader(
        TensorDataset(torch.empty((0, 2)), torch.empty((0,), dtype=torch.long)),
        batch_size=4,
    )

    tuner = model_tuner_module.ModelTuner(config=config)
    tuner.register_model(model)
    tuner.register_optimiser(optimizer)
    tuner.register_dataLoaders(empty_loader, empty_loader)

    with pytest.raises(ValueError, match="no samples"):
        tuner.train(epoch=1)
    with pytest.raises(ValueError, match="no samples"):
        tuner.test()
