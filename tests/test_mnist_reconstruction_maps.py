"""Check per-pixel reconstruction diagnostics for both decoder conventions."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("loss_type", ["bernoulli", "mse"])
def test_pixel_statistics_use_all_rows(loss_type):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/model/reconstruction.py"
    spec = importlib.util.spec_from_file_location("reconstruction_stats", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Parameter(torch.tensor([.2, -.4]))
            self.config = SimpleNamespace(loss_type=loss_type)

        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            return self.output.expand_as(x), None, None, None

    model = Model()
    images = torch.tensor([[0., 1.], [.1, .2], [.9, .9]])
    batches = ((x.unsqueeze(1), None) for x in images.split(2))
    result = module.reconstruction_error_maps(model, batches)
    values = model.output.sigmoid() if loss_type == "bernoulli" else model.output
    errors = values.double() - images.double()
    assert result["count"] == 3 and model.training
    torch.testing.assert_close(result["bias"], errors.mean(dim=0))
    torch.testing.assert_close(result["mse"], errors.square().mean(dim=0))
    with pytest.raises(ValueError, match="at least one"):
        module.reconstruction_error_maps(model, [])
    assert model.training
