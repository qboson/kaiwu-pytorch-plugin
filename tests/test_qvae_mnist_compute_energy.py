"""QVAE MNIST energy evaluation must preserve module training modes."""

import os
import subprocess
import sys


def test_compute_energy_restores_nested_module_modes_on_success_and_failure():
    """Evaluation must restore every module mode even when energy() raises."""
    script = r'''
import logging
import sys
import types

import torch

root = sys.argv[1]
sys.path.insert(0, root + "/example/qvae_mnist")

def install_module(name, **attributes):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module

# Keep this regression test independent from optional QVAE and Kaiwu packages.
install_module(
    "model",
    Config=object,
    FeatureExtractor=object,
    MnistQVAE=object,
)
install_module("utils")
install_module("utils.helpers", plot_MNIST_output=object(), t_SNE=object(), create_tsne_animation=object())
install_module("utils.loadMNIST", loadMNIST=object())
install_module("utils.logging", get_logger=logging.getLogger)
install_module(
    "utils.exception",
    ValueError=ValueError,
    TypeError=TypeError,
    BuildError=RuntimeError,
)
install_module("pandas")
install_module("seaborn")
install_module("tqdm", tqdm=lambda iterable, **_: iterable)
install_module("matplotlib")
install_module("matplotlib.pyplot")

from trainer.trainer import Trainer

class EnergyModel(torch.nn.Module):
    def __init__(self, should_fail=False):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=0.5)
        self.batch_norm = torch.nn.BatchNorm1d(2)
        self.should_fail = should_fail

    def energy(self, x, loss_type):
        if self.should_fail:
            raise RuntimeError("sentinel")
        return EnergyValue()

class EnergyValue:
    def cpu(self):
        return self

    def numpy(self):
        return self

    def tolist(self):
        return [2.0, 2.0]

trainer = Trainer.__new__(Trainer)
trainer.config = types.SimpleNamespace(loss_type="mse")
dataloader = [(torch.ones(2, 2), torch.zeros(2, dtype=torch.long))]

for should_fail in (False, True):
    model = EnergyModel(should_fail=should_fail)
    model.train()
    model.batch_norm.eval()
    expected_modes = {module: module.training for module in model.modules()}

    try:
        actual = trainer.compute_energy(model, dataloader)
    except RuntimeError as error:
        if not should_fail or str(error) != "sentinel":
            raise
    else:
        if should_fail:
            raise AssertionError("compute_energy swallowed the sentinel failure")
        assert actual == [2.0, 2.0]

    actual_modes = {module: module.training for module in model.modules()}
    assert actual_modes == expected_modes
'''
    root = os.path.dirname(os.path.dirname(__file__))
    result = subprocess.run(
        [sys.executable, "-c", script, root],
        cwd=root,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
