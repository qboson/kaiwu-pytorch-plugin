"""ETTh1 metric collection should not reconfigure subsequent training."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.fixture
def evaluate():
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("evaluation_state", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(1.0)
        self.frozen = nn.BatchNorm1d(2)
        self.deq = SimpleNamespace(get_last_stats=lambda: {"forward_nstep": 2})

    def forward(self, history):
        assert not self.training and not self.dropout.training and not self.frozen.training
        assert not torch.is_grad_enabled()
        return self.dropout(history)


def test_validation_does_not_disable_training_dropout(evaluate):
    model = Forecaster().train()
    model.frozen.eval()
    rows = torch.ones(3, 2)
    metrics = evaluate(model, [(rows, rows)])
    assert metrics == {"mse": 0, "mae": 0, "steps": 2}
    assert model.training and model.dropout.training and not model.frozen.training
    assert model.dropout(rows).count_nonzero() == 0


def test_restore_mixed_modes_after_loader_failure(evaluate):
    model = Forecaster().eval()
    model.dropout.train()

    def batches():
        yield torch.ones(2, 2), torch.ones(2, 2)
        raise ValueError("incomplete input")

    with pytest.raises(ValueError, match="incomplete input"):
        evaluate(model, batches())
    assert not model.training and model.dropout.training and not model.frozen.training


def test_eval_only_stays_in_eval(evaluate):
    model = Forecaster().eval()
    rows = torch.ones(1, 2)
    evaluate(model, [(rows, rows)])
    assert not any(m.training for m in model.modules())
