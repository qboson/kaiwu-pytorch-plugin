"""Stop invalid FID runs before they replace a valid report."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def helpers(monkeypatch):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/helpers.py"
    spec = importlib.util.spec_from_file_location("mnist_helpers", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gif", SimpleNamespace(frame=lambda fn: fn))
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchmetrics.image.fid",
                        SimpleNamespace(FrechetInceptionDistance=None))
    spec.loader.exec_module(module)
    return module


class Metric:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def to(self, _device):
        return self

    def update(self, batch, real):
        self.calls.append((len(batch), real))

    def compute(self):
        return torch.tensor(self.value)


@pytest.mark.parametrize("source", ["real", "generated", "score"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_invalid_values_preserve_report(helpers, monkeypatch, tmp_path, source, invalid):
    metric = Metric(invalid if source == "score" else 1.5)
    backend = sys.modules["torchmetrics.image.fid"]
    monkeypatch.setattr(backend, "FrechetInceptionDistance", lambda **kw: metric)
    monkeypatch.setattr(helpers, "FrechetInceptionDistance", lambda **kw: metric, raising=False)
    real = torch.zeros(3, 784)
    fake = torch.ones_like(real)
    if source != "score":
        (real if source == "real" else fake)[-1, 50] = invalid
    trainer = SimpleNamespace(config=SimpleNamespace(num_epochs=1),
                              model=SimpleNamespace(_latent_dimensions=2))
    report = tmp_path / "fid_results.txt"
    report.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match=source):
        helpers.evaluate_qvae_fid(trainer, fake, real, "cpu", tmp_path, batch_size=2)
    assert report.read_text(encoding="utf-8") == "previous"
    expected = [(2, True), (1, True), (2, False), (1, False)]
    assert metric.calls == expected[:{"real": 1, "generated": 3, "score": 4}[source]]
