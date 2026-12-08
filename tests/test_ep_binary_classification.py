"""Test the offline EP example with the real model and a two-state sampler."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[1] / "example/ep_binary_classification.py"
    spec = importlib.util.spec_from_file_location("ep_binary_classification", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_improves_held_out_accuracy(example):
    state = torch.random.get_rng_state()

    report = example.run_example()

    assert report["train_examples"] == 32
    assert report["test_examples"] == 64
    assert report["test_accuracy_before"] == 0.5
    assert report["test_accuracy_after"] >= 0.95
    assert report == example.run_example()
    assert torch.equal(state, torch.random.get_rng_state())


def test_main_prints_accuracy(example, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["ep_binary_classification", "--steps", "1"])
    example.main()
    assert '"test_accuracy_after"' in capsys.readouterr().out
