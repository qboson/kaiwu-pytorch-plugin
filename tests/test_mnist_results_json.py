"""Results should round-trip settings accepted during trainer setup."""

import json
import numpy as np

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


def test_result_schema_with_path_and_numpy_settings(trainer_module, tmp_path):
    config = SimpleNamespace(use_cuda=False, output_dir=tmp_path,
                             activation_fct=torch.nn.ReLU(), data_path=tmp_path / "data",
                             classifier_kwargs={"epochs_mlp": np.int64(12), "rate": np.float32(0.5)})
    trainer = trainer_module.Trainer(config)
    trainer.train_losses.append(1.5)
    trainer.save_results()
    result = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert result["train_losses"] == [1.5]
    assert result["config"]["output_dir"] == str(tmp_path)
    assert result["config"]["data_path"] == str(tmp_path / "data")
    assert result["config"]["activation_fct"] == "ReLU"
    assert result["config"]["classifier_kwargs"] == {"epochs_mlp": 12, "rate": 0.5}
    assert config.output_dir == tmp_path


def test_serialization_error_keeps_previous_report(trainer_module, tmp_path):
    report = tmp_path / "results.json"
    report.write_text('{"train_losses": [3]}')
    config = SimpleNamespace(use_cuda=False, output_dir=str(tmp_path), setting=object())
    with pytest.raises(TypeError):
        trainer_module.Trainer(config).save_results()
    assert json.loads(report.read_text()) == {"train_losses": [3]}
