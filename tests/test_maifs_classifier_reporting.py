"""Exercise the three example reports without submitting a CIM job."""

import ast
import importlib.util
from pathlib import Path
import sys

import torch

import kaiwu


def test_classifier_reports_are_inference_only(monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / "example/feature_selection/neural_network_kaiwu_cim.py"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.setattr(kaiwu, "__path__", list(kaiwu.__path__))
    spec = importlib.util.spec_from_file_location("neural_network_cim", path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(entry, "_init_kaiwu_license_from_env", lambda: None)
    observed = []

    def record(model, args, logits):
        observed.append((type(model).__name__, model.training, logits.requires_grad))

    def fit(selector, loader, criterion, optimizer, train_epochs):
        assert torch.is_grad_enabled()
        assert selector.solver == "kaiwu_cim"
        assert selector.cardinality_k == 2
        assert (train_epochs, selector.mask_update_epochs) == (20, 5)
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.param_groups[0]["lr"] == 0.01
        selector.model.register_forward_hook(record)

    monkeypatch.setattr(entry.FeatureSelectionWrapper, "fit_weights", fit)
    with torch.random.fork_rng(devices=[]):
        entry.main()
    reports = [ast.literal_eval(line) for line in capsys.readouterr().out.splitlines()
               if line.startswith("{")]
    assert [row["model"] for row in reports] == ["cnn", "rnn", "lstm"]
    assert [row["signal_features"] for row in reports] == [[10, 45], [1, 6], [1, 6]]
    assert all(0 <= row["accuracy"] <= 1 and row["loss"] >= 0 for row in reports)
    assert observed == [(name, False, False) for name in ("TinyCNN", "SimpleRNN", "SimpleLSTM")]
