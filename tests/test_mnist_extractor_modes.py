"""A feature probe must not leave the training model in eval mode."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, fail):
        super().__init__()
        self.norm = nn.BatchNorm1d(2)
        self.dropout = nn.Dropout()
        self.fail = fail

    def forward(self, x):
        assert not torch.is_grad_enabled()
        assert not any(module.training for module in self.modules())
        q = self.dropout(self.norm(x))
        if self.fail:
            raise RuntimeError("encoder failed")
        return None, None, q, q


@pytest.mark.parametrize("method", ["extract", "transform"])
@pytest.mark.parametrize("fail", [False, True])
def test_probe_preserves_mixed_training_flags(method, fail):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/model/feature_extractor.py"
    spec = importlib.util.spec_from_file_location("feature_extractor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = Encoder(fail).train()
    model.dropout.eval()
    extractor = module.FeatureExtractor(model)
    x = torch.ones(3, 2)
    data = [(x, torch.arange(3))] if method == "extract" else x

    if fail:
        with pytest.raises(RuntimeError, match="encoder failed"):
            getattr(extractor, method)(data)
    else:
        getattr(extractor, method)(data)
    assert model.training and model.norm.training
    assert not model.dropout.training
    assert model.norm.num_batches_tracked.item() == 0
