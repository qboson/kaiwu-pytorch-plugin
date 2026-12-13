"""In-process EP runs must not change later experiments' backend settings."""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch


def settings():
    cudnn = torch.backends.cudnn
    return (torch.get_num_threads(), torch.get_float32_matmul_precision(),
            cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic)


@pytest.mark.parametrize("fail", [False, True])
def test_main_restores_backend_flags(monkeypatch, tmp_path, fail):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_runtime", path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    seen = []

    def train(args, output_dir):
        seen.append(settings())
        if fail:
            raise RuntimeError("training stopped")

    monkeypatch.setattr(entry, "_train", train)
    monkeypatch.setattr(sys, "argv", ["ep", "--output-dir", str(tmp_path / "run"),
                                     "--threads", "1"])
    initial = settings()
    cudnn = torch.backends.cudnn
    try:
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("medium")
        cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic = True, True, False
        caller = settings()
        if fail:
            with pytest.raises(RuntimeError, match="training stopped"):
                entry.main()
        else:
            entry.main()
        assert seen == [(1, "highest", False, False, True)]
        assert settings() == caller
    finally:
        torch.set_num_threads(initial[0])
        torch.set_float32_matmul_precision(initial[1])
        cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic = initial[2:]
