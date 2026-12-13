"""Exercise both quick starts without an SDK license or CUDA allocation."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import kaiwu.classical as classical
import kaiwu.torch_plugin as plugin


class _Sampler:
    def solve(self, matrix):
        return np.ones((1, matrix.shape[0]), dtype=np.int8)


@pytest.mark.parametrize("script, model", [
    ("run_bm.py", "BoltzmannMachine"),
    ("run_rbm.py", "RestrictedBoltzmannMachine"),
])
def test_quick_start_uses_input_device_with_cuda_available(monkeypatch, script, model):
    constructor = getattr(plugin, model)

    def build(*args, **kwargs):
        # Model defaults would otherwise pick CUDA even for CPU data.
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "is_available", lambda: True)
            assert kwargs.get("device") == torch.device("cpu")
            return constructor(*args, **kwargs)

    monkeypatch.setattr(plugin, model, build)
    monkeypatch.setitem(sys.modules, "license_activate", SimpleNamespace(ensure_license=lambda: None))
    monkeypatch.setattr(classical, "SimulatedAnnealingOptimizer", lambda **kwargs: _Sampler())
    path = Path(__file__).resolve().parents[1] / "example" / script
    with torch.random.fork_rng(devices=[]):
        result = runpy.run_path(str(path), run_name="__main__")
    assert result["x"].device == result["s"].device == result["rbm"].device
    assert torch.isfinite(result["objective"])
    for parameter in result["rbm"].parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
