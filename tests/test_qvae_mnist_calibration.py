"""Numerical checks for the held-out MNIST reliability report."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_reliability_report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/qvae_mnist"))
    from calibration import calibration_report

    result = calibration_report(["a", "c", "b"], [[1, 0], [.75, .25], [.5, .5]], ["a", "b"], 4)
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["brier_score"] == pytest.approx((0 + 1.625 + .5) / 3)
    assert result["expected_calibration_error"] == pytest.approx((.5 + .75) / 3)
    assert [row["count"] for row in result["bins"]] == [1, 2]
    with pytest.raises(ValueError, match="normalized"):
        calibration_report(["a"], np.array([[.3, .9]]), ["a", "b"])


def test_cli_writes_report_from_one_probability_pass(monkeypatch, tmp_path):
    import torch

    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    monkeypatch.syspath_prepend(str(root))
    calls = []

    class Pipeline:
        classes_ = np.array([0, 1])

        def fit(self, *_args):
            return self

        def predict_proba(self, data):
            calls.append(len(data))
            return np.array([[.8, .2], [.35, .65]])

    batch = [(torch.ones(2, 4), torch.tensor([0, 1]))]
    monkeypatch.setitem(sys.modules, "model", SimpleNamespace(Config=lambda **kw: SimpleNamespace(**kw)))
    monkeypatch.setitem(sys.modules, "downstream", SimpleNamespace(get_full_pipeline=lambda _: Pipeline()))
    monkeypatch.setitem(sys.modules, "utils.loadMNIST", SimpleNamespace(loadMNIST=lambda **kw: (batch, batch)))
    monkeypatch.setitem(sys.modules, "license_activate", SimpleNamespace(ensure_license=lambda: None))
    monkeypatch.setattr(sys, "argv", ["run_pipeline", "--output-dir", str(tmp_path), "--calibration-report"])
    spec = importlib.util.spec_from_file_location("calibration_cli", root / "run_pipeline.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main()
    result = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert result["test_accuracy"] == result["calibration"]["accuracy"] == 1
    assert calls == [2]
