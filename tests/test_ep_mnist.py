"""Exercise the MNIST CLI with synthetic data and a deterministic sampler."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


class SyntheticMNIST:
    """Tiny images; accessing the official test split is a test failure."""

    def __init__(self, _path, train, download):
        assert train, "validation-only runs must not load the test split"
        self.data = (torch.arange(8 * 784) % 256).to(torch.uint8).reshape(8, 28, 28)
        self.targets = torch.arange(8)

    def __len__(self):
        return len(self.targets)


class CandidateSampler:
    """Return two valid candidates without a licensed solve or random state."""

    def __init__(self, **settings):
        self.settings = settings

    def solve(self, matrix):
        rows = np.ones((2, len(matrix)))
        rows[1, ::2] = -1
        return rows


@pytest.fixture
def entry(monkeypatch):
    """Load the real entrypoint and replace only data acquisition and sampling."""
    pytest.importorskip("torchvision", reason="install example/ep_mnist/requirements.txt")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist_entry", path)
    module = importlib.util.module_from_spec(spec)
    search_path = list(sys.path)
    spec.loader.exec_module(module)
    assert sys.path == search_path, "importing the example must not alter sys.path"
    monkeypatch.setattr(module, "MNIST", SyntheticMNIST)
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", CandidateSampler)
    return module


@pytest.mark.parametrize("conv", [False, True])
def test_training_and_checkpoint_evaluation(entry, monkeypatch, tmp_path, conv):
    """Restore saved configuration and metrics, even with conflicting CLI options."""
    output = tmp_path / "train"
    options = ["train_mnist", "--output-dir", str(output), "--validation-only",
               "--n-val", "2", "--limit-train", "4", "--limit-eval", "2",
               "--hidden", "2", "--channels", "1", "--epochs", "1",
               "--batch-size", "2", "--seed", "7", "--split-seed", "3"]
    if conv:
        options.extend(["--conv", "--crop", "--normalize"])
    monkeypatch.setattr(sys, "argv", options)
    entry.main()
    summary = json.loads((output / ("summary_conv.json" if conv else "summary.json")).read_text())
    assert (summary["n_train"], summary["n_val"], summary["n_test"]) == (4, 2, 0)
    assert "test_accuracy" not in summary
    checkpoint = torch.load(output / "checkpoint.pt", weights_only=True)
    assert checkpoint["config"]["split_seed"] == 3
    evaluation = tmp_path / "evaluate"
    monkeypatch.setattr(sys, "argv", ["train_mnist", "--evaluate", str(output / "checkpoint.pt"),
                                      "--output-dir", str(evaluation), "--hidden", "99",
                                      "--seed", "99", "--split-seed", "99"])
    entry.main()
    restored = json.loads((evaluation / "evaluation.json").read_text())
    assert restored["epoch"] == 1
    assert "test_accuracy" not in restored
    for metric in ("train_accuracy", "val_accuracy", "train_error", "val_error"):
        assert restored[metric] == summary["history"][-1][metric]
    assert not (output / "checkpoint.tmp").exists()

    def official_test_split(_path, train, download):
        assert not train, "final evaluation must only load the official test split"
        return SyntheticMNIST(_path, train=True, download=download)

    sampler_settings = []

    def record_sampler(**settings):
        sampler_settings.append(settings)
        return CandidateSampler(**settings)

    accuracy = entry._accuracy

    def check_preprocessing(model, settings, loader):
        images = SyntheticMNIST(None, train=True, download=False).data[:2]
        expected = entry._prepare_features(images, crop=conv, normalize=conv)
        torch.testing.assert_close(loader.dataset.tensors[0], torch.from_numpy(expected))
        return accuracy(model, settings, loader)

    monkeypatch.setattr(entry, "_accuracy", check_preprocessing)
    monkeypatch.setattr(entry, "MNIST", official_test_split)
    monkeypatch.setattr(entry, "SimulatedAnnealingOptimizer", record_sampler)
    final_test = tmp_path / "final-test"
    monkeypatch.setattr(sys, "argv", ["train_mnist", "--evaluate", str(output / "best_checkpoint.pt"),
                                      "--test-only", "--output-dir", str(final_test),
                                      "--limit-eval", "3", "--sa-iterations", "9"])
    entry.main()
    final = json.loads((final_test / "evaluation.json").read_text())
    assert final["epoch"] == 1
    assert 0.0 <= final["test_accuracy"] <= 1.0
    assert final["test_sa_calls"] == 2  # Use the saved limit, not the CLI override.
    assert "train_accuracy" not in final and "val_accuracy" not in final
    assert sampler_settings == [checkpoint["eval_sampler"]]


def test_keep_best_validation_epoch(entry, monkeypatch, tmp_path):
    """Keep the earliest best weights even after a tie and a worse final epoch."""
    scores = iter((0.25, 0.75, 0.75, 0.5))
    epochs = iter(range(1, 5))

    def train_epoch(model, *_args):
        with torch.no_grad():
            model.layers[0].bias.fill_(next(epochs))
        return 0.0

    monkeypatch.setattr(entry, "_train_epoch", train_epoch)
    monkeypatch.setattr(entry, "_metrics", lambda *_args: {"val_accuracy": next(scores)})
    output = tmp_path / "tune"
    monkeypatch.setattr(sys, "argv", ["train_mnist", "--output-dir", str(output),
                                      "--validation-only", "--n-val", "2", "--hidden", "2",
                                      "--batch-size", "2", "--epochs", "4"])
    entry.main()
    best = torch.load(output / "best_checkpoint.pt", weights_only=True)
    latest = torch.load(output / "checkpoint.pt", weights_only=True)
    summary = json.loads((output / "summary.json").read_text())
    assert (summary["best_epoch"], summary["best_val_accuracy"]) == (2, 0.75)
    assert best["epoch"] == 2 and latest["epoch"] == 4
    assert torch.all(best["state_dict"]["layers.0.bias"] == 2)
    assert torch.all(latest["state_dict"]["layers.0.bias"] == 4)


@pytest.mark.parametrize("flag,value", [
    ("--epochs", "0"), ("--batch-size", "-1"), ("--beta", "nan"),
    ("--lr", "inf"), ("--input-scale", "0"), ("--split-seed", "-1"),
])
def test_invalid_arguments_create_no_output(entry, monkeypatch, tmp_path, flag, value):
    """Reject invalid inputs before creating output or loading data."""
    output = tmp_path / "invalid"
    monkeypatch.setattr(sys, "argv", ["train_mnist", "--output-dir", str(output), flag, value])
    with pytest.raises(SystemExit):
        entry.main()
    assert not output.exists()


def test_training_refuses_existing_output(entry, monkeypatch, tmp_path):
    """The training CLI protects prior results before doing any work."""
    marker = tmp_path / "keep.txt"
    marker.write_text("original")
    monkeypatch.setattr(sys, "argv", ["train_mnist", "--output-dir", str(tmp_path)])
    with pytest.raises(FileExistsError):
        entry.main()
    assert marker.read_text() == "original"


def test_conv_penalty_crop_normalize_adam_round_trip(entry, monkeypatch, tmp_path):
    """Exercise the convolutional one-hot penalty, preprocessing and Adam options."""
    output = tmp_path / "train_conv"
    options = [
        "train_mnist", "--output-dir", str(output), "--validation-only",
        "--n-val", "2", "--limit-train", "4", "--limit-eval", "2",
        "--conv", "--channels", "1", "--output-penalty", "1.0",
        "--crop", "--normalize", "--optimizer", "adam", "--lr", "0.001",
        "--sa-t0", "20", "--sa-alpha", "0.9", "--sa-iterations", "2",
        "--sa-size-limit", "6", "--epochs", "1", "--batch-size", "2",
    ]
    monkeypatch.setattr(sys, "argv", options)
    entry.main()
    summary = json.loads((output / "summary_conv.json").read_text())
    assert summary["output_penalty"] == 1.0
    assert summary["crop"] is True
    assert summary["normalize"] is True
    assert summary["optimizer"] == "adam"
    assert summary["train_sampler"]["initial_temperature"] == 20.0
    assert summary["train_sampler"]["size_limit"] == 6
    evaluation = tmp_path / "eval_conv"
    monkeypatch.setattr(
        sys, "argv", ["train_mnist", "--evaluate", str(output / "checkpoint.pt"),
                      "--output-dir", str(evaluation)]
    )
    entry.main()
    restored = json.loads((evaluation / "evaluation.json").read_text())
    assert restored["val_accuracy"] == summary["history"][-1]["val_accuracy"]
