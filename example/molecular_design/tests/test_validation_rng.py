"""Validation uses repeatable Gibbs draws without advancing training RNGs."""
import importlib
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture(params=["sqa", "cim_sa"])
def molecular(request, monkeypatch):
    """Load each example tree independently despite their shared package name."""
    def package_modules():
        return {name: module for name, module in sys.modules.items()
                if name == "qc_mol_design" or name.startswith("qc_mol_design.")}

    saved = package_modules()
    for name in saved:
        del sys.modules[name]
    root = Path(__file__).resolve().parents[1] / request.param
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("KPP_STATS_ENABLED", "false")
    # Load the real BM/RBM implementations without the public plugin initializer,
    # which eagerly imports optional Kaiwu solver SDKs unrelated to validation.
    plugin_root = Path(__file__).resolve().parents[3] / "src/kaiwu/torch_plugin"
    plugin = ModuleType("_validation_kpp")
    plugin.__path__ = [str(plugin_root)]
    bm = ModuleType("_validation_kpp.bm")
    bm.__path__ = [str(plugin_root / "bm")]
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    monkeypatch.setitem(sys.modules, bm.__name__, bm)
    for module_name, class_name in (
        ("full_boltzmann_machine", "BoltzmannMachine"),
        ("restricted_boltzmann_machine", "RestrictedBoltzmannMachine"),
    ):
        module = importlib.import_module(f"_validation_kpp.bm.{module_name}")
        setattr(plugin, class_name, getattr(module, class_name))
    monkeypatch.setitem(sys.modules, "kaiwu.torch_plugin", plugin)
    try:
        config = importlib.import_module("qc_mol_design.config")
        cd = importlib.import_module("qc_mol_design.training.cd_trainer")
        qc = importlib.import_module("qc_mol_design.training.qc_trainer")
        monkeypatch.setitem(config.N_BINS_PER_PROP, "qed", 2)
        monkeypatch.setitem(config.N_BINS_PER_PROP, "logp", 2)
        monkeypatch.setitem(config.N_BINS_PER_PROP, "sas", 2)
        monkeypatch.setattr(config.CFG, "n_hidden", 3)
        monkeypatch.setattr(config.CFG, "fp_dim", 4)
        yield SimpleNamespace(config=config, cd=cd, qc=qc)
    finally:
        for name in package_modules():
            del sys.modules[name]
        sys.modules.update(saved)
        for name in list(sys.modules):
            if name.startswith("_validation_kpp."):
                del sys.modules[name]


def model_and_data(molecular, device):
    # Nonzero fixed weights and synthetic categorical labels need no dataset,
    # license, molecular featurization, or annealing backend.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        model = molecular.cd.CRBM()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(0, 0.4)
        f = torch.randn(8, 4)
    labels = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                           [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]])
    y = torch.nn.functional.one_hot(labels, 2).reshape(8, 6).float()
    return model.to(device), y.to(device), f.to(device)


DEVICES = ["cpu"] + ([f"cuda:{i}" for i in range(torch.cuda.device_count())]
                       if torch.cuda.is_available() else
                       [pytest.param("cuda:0", marks=pytest.mark.skip(reason="CUDA unavailable"))])


@pytest.mark.parametrize("device", DEVICES)
def test_validation_repeats_gibbs_metric_and_preserves_rng(molecular, device):
    model, y, f = model_and_data(molecular, device)
    before_weights = {name: value.clone() for name, value in model.state_dict().items()}
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    # Independently compute the original one-step sampled metric on seed 0.
    with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
        torch.manual_seed(0)
        h = model.sample_h(model.p_h_given_yf(y, f))
        reconstructed = model.sample_y_from_logits(model.p_y_given_hf_logits(h, f))
        assert torch.all((h == 0) | (h == 1))
        assert torch.all(reconstructed.reshape(-1, 3, 2).sum(-1) == 1)
        expected = float((model.free_energy(y, f) - model.free_energy(reconstructed, f)).mean())

    # Both trainer modules must use the fixed helper. Different caller seeds
    # must neither change validation nor be replaced by the validation seed.
    for seed in (13, 94):
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            cpu_before = torch.get_rng_state().clone()
            cuda_before = torch.cuda.get_rng_state_all() if cuda_devices else []
            for helper in (molecular.cd._reconstruction_free_energy_difference,
                           molecular.qc._reconstruction_free_energy_difference):
                for _ in range(2):
                    actual = helper(model, y, f)
                    assert math.isfinite(actual)
                    assert actual == expected
                    assert torch.equal(torch.get_rng_state(), cpu_before)
                    cuda_after = torch.cuda.get_rng_state_all() if cuda_devices else []
                    for before, after in zip(cuda_before, cuda_after):
                        assert torch.equal(before, after)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before_weights[name], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("trainer_kind", ["cd", "qc"])
def test_trainer_validation_does_not_perturb_later_training(molecular, trainer_kind, monkeypatch):
    module = getattr(molecular, trainer_kind)
    model, y, f = model_and_data(molecular, "cpu")
    cfg = molecular.config.CFG
    monkeypatch.setattr(type(cfg), "device", property(lambda self: torch.device("cpu")))
    monkeypatch.setattr(cfg, "epochs", 5)
    monkeypatch.setattr(cfg, "patience", 2)

    class Fingerprint(torch.nn.Module):
        def forward(self, features, adjacency, degrees):
            return features

    trainer_class = module.CDTrainer if trainer_kind == "cd" else module.QCTrainer
    trainer = trainer_class(Fingerprint(), model, torch.nn.Linear(3, 1))
    properties = torch.zeros(8, 3)
    loader = [(f, torch.zeros(8, 1, 1), torch.zeros(8, 1), y, properties)]
    draws = []

    def fixed_model_step(*args, **kwargs):
        draws.append(torch.rand(7))
        return 0.0

    # Hold updates fixed to isolate validation, while retaining actual Gibbs
    # sampling and free-energy evaluation inside the real training loops.
    monkeypatch.setattr(module, f"_{trainer_kind}_step", fixed_model_step)
    monkeypatch.setattr(module, "_train_property_predictor", lambda *args: [])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        expected_draws = [torch.rand(7) for _ in range(3)]
        expected_state = torch.get_rng_state().clone()
        torch.random.default_generator.manual_seed(71)
        history = trainer.train(loader, loader)
        assert torch.equal(torch.get_rng_state(), expected_state)
    # Equal validation scores should stop after the configured patience.
    assert len(history) == 3
    assert len({epoch["val_free_energy_difference"] for epoch in history}) == 1
    for actual, expected in zip(draws, expected_draws):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
