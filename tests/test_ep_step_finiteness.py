"""Exercise a cancelling objective with an unrepresentable derivative."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.mark.parametrize("beta", [1e-39, 2.0])
def test_zero_objective_can_have_nonfinite_derivative(beta, monkeypatch):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_grad", path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    model = entry.EquilibriumPropagation(layer_sizes=(1, 10))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.tensor([0])))

    def states(inputs, sampler, target=None, beta=0):
        return [torch.full((len(inputs), 10), -1. if target is None else 1.)]

    monkeypatch.setattr(model, "equilibrate", states)
    if beta < 1e-30:
        with pytest.raises(RuntimeError, match="non-finite EP gradient"):
            entry._train_epoch(model, None, opt, loader, beta)
        assert not opt.state
        assert all(p.grad is None and not p.count_nonzero() for p in model.parameters())
    else:
        assert entry._train_epoch(model, None, opt, loader, beta) == 0.0
        assert opt.state
        for p in model.parameters():
            torch.testing.assert_close(p, torch.full_like(p, 0.1))
