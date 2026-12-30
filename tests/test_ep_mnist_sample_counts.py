"""EP metrics must use the rows produced by the loader."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def entry():
    """Load the example without downloading MNIST or starting a solver."""
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PerfectModel(torch.nn.Module):
    """Predict the supplied digit and report its mean as the objective."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def equilibrate(self, inputs, *_args):
        return inputs

    def objective(self, inputs, *_args):
        return inputs.float().mean() * self.scale


def _metrics(entry, monkeypatch, indices):
    monkeypatch.setattr(entry, "SimulatedAnnealingOptimizer", lambda **kwargs: object())
    monkeypatch.setattr(entry, "_readout", lambda model, inputs: inputs)
    digits = torch.arange(5)
    data = torch.utils.data.TensorDataset(digits, digits)
    loader = torch.utils.data.DataLoader(data, sampler=indices, batch_size=2)
    model = PerfectModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    return (
        lambda: entry._accuracy(model, {}, loader),
        lambda: entry._train_epoch(model, None, optimizer, loader, 1.0),
    )


@pytest.mark.parametrize("indices", [[1, 2, 3], [0, 1, 2, 3, 4, 4], list(range(5))])
def test_metrics_follow_sampler(entry, monkeypatch, indices):
    accuracy, objective = _metrics(entry, monkeypatch, indices)
    assert accuracy() == 1.0
    assert objective() == pytest.approx(sum(indices) / len(indices))


@pytest.mark.parametrize("index", [0, 1])
def test_empty_sampler_has_no_metric(entry, monkeypatch, index):
    metric = _metrics(entry, monkeypatch, [])[index]
    with pytest.raises(ValueError, match="no samples"):
        metric()
