"""Regression tests for evaluating the ETTh1 example with a moved model."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ),
    ],
)
def test_evaluate_accepts_cpu_float32_loader_with_float64_model(device: str) -> None:
    """Validation batches follow the forecaster's live placement and precision."""
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = spec_from_file_location("etth1_example", path)
    assert spec and spec.loader
    example = module_from_spec(spec)
    spec.loader.exec_module(example)

    model = example.DEQForecaster(
        seq_len=4,
        pred_len=2,
        sampler=None,
        config=example.QDEQConfig(f_thres=4),
        d_model=4,
        n_heads=1,
        d_ff=8,
    ).to(device=device, dtype=torch.float64).eval()
    history = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    target = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    loader = DataLoader(TensorDataset(history, target), batch_size=2)
    with torch.no_grad():
        forecast = model(history.to(device=device, dtype=torch.float64)).cpu()
    error = forecast - target

    metrics = example.evaluate(model, loader)

    assert metrics["mse"] == pytest.approx(error.square().mean().item())
    assert metrics["mae"] == pytest.approx(error.abs().mean().item())
