"""A shared activation receives a combined gradient but one Adam step."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def trainer_module(monkeypatch):
    pytest.importorskip("seaborn")
    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    # The trainer only needs the plotting functions for these tests.
    for name in ("model", "utils.loadMNIST", "utils.helpers", "utils.logging",
                 "utils.exception", "offline_mnist.model_tuner"):
        monkeypatch.setitem(sys.modules, name, Mock())
    spec = importlib.util.spec_from_file_location(
        "offline_mnist.trainer", root / "trainer/trainer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("shared", [True, False])
def test_vae_parameter_ownership(trainer_module, tmp_path, shared):
    cfg = SimpleNamespace(type="QVAE", use_cuda=False, output_dir=tmp_path,
                          lr=0.01, bm_lr=0.05)
    trainer = trainer_module.Trainer(cfg)
    model = torch.nn.Module()
    activation = torch.nn.PReLU()
    model.encoder = torch.nn.Sequential(activation)
    model.decoder = torch.nn.Sequential(activation if shared else torch.nn.PReLU())
    model.bm = torch.nn.Linear(1, 1)
    trainer.model = model
    trainer_module.ModelTuner.return_value = Mock()
    tuner = trainer._setup_tuner()
    vae, prior = tuner.register_two_optimisers.call_args.args
    inputs = torch.tensor([[-2.], [-1.]])
    (model.encoder(inputs) + model.decoder(inputs)).sum().backward()
    torch.testing.assert_close(activation.weight.grad,
                               torch.tensor([-6. if shared else -3.]))
    vae.step()
    assert vae.state[activation.weight]["step"].item() == 1
    torch.testing.assert_close(activation.weight, torch.tensor([0.26]))
    group = vae.param_groups[0]["params"]
    assert len(group) == (1 if shared else 2)
    assert set(prior.param_groups[0]["params"]) == set(model.bm.parameters())
    assert set(group).isdisjoint(model.bm.parameters())
