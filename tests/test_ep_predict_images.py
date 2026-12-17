"""Check EP digit inference without an MNIST download or licensed solver."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


@pytest.fixture
def script(monkeypatch):
    pytest.importorskip("torchvision")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example/ep_mnist"))
    import predict_images
    return predict_images


def test_grayscale_row_major_and_shape(script, tmp_path):
    from PIL import Image
    pixels = np.zeros((28, 28), dtype=np.uint8)
    pixels[1, 2] = 51
    path = tmp_path / "digit.png"
    Image.fromarray(pixels).convert("RGB").save(path)
    inputs = script.load_image(path)
    assert inputs.shape == (784,)
    assert inputs[30].item() == pytest.approx(0.2)
    Image.new("L", (30, 28)).save(path)
    with pytest.raises(ValueError, match="28x28"):
        script.load_image(path)


def test_local_image_replays_checkpoint_preprocessing(script, monkeypatch, tmp_path):
    from PIL import Image

    config = {"conv": False, "hidden": 4, "input_scale": 2, "crop": True, "normalize": True}
    model = script._build_model(argparse.Namespace(**config))
    ckpt = tmp_path / "crop.pt"
    torch.save({"config": config, "state_dict": model.state_dict(), "eval_sampler": {}}, ckpt)
    raw = torch.zeros((28, 28), dtype=torch.uint8)
    raw[8:16, 17:20] = 128
    path = tmp_path / "sample.png"
    Image.fromarray(raw.numpy()).save(path)
    expected = torch.from_numpy(script._prepare_features(raw.unsqueeze(0), crop=True, normalize=True))
    seen = []
    def check(net, inputs, _sampler):
        torch.testing.assert_close(inputs, expected)
        seen.append(True)
        return [torch.ones(1, 4), torch.ones(1, 10)]
    monkeypatch.setattr(type(model), "equilibrate", check)
    monkeypatch.setattr(script, "SimulatedAnnealingOptimizer", lambda: object())
    list(script.predict(ckpt, [path], "cpu"))
    assert seen == [True]


def test_checkpoint_cli_emits_predictions_in_input_order(script, tmp_path, monkeypatch, capsys):
    import json
    from PIL import Image
    config = {"hidden": 4, "conv": False, "input_scale": 2}
    model = script._build_model(argparse.Namespace(**config))
    with torch.no_grad():
        model.layers[-1].weight.zero_()
        model.layers[-1].bias[6] = 5
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": config, "state_dict": model.state_dict(),
                "eval_sampler": {"rand_seed": 31}}, checkpoint)

    class Sampler:
        def __init__(self, rand_seed):
            assert rand_seed == 31

        def solve(self, matrix):
            assert not torch.is_grad_enabled()
            return np.ones((1, len(matrix)))

    monkeypatch.setattr(script, "SimulatedAnnealingOptimizer", Sampler)
    paths = [tmp_path / name for name in ("left.png", "right.png")]
    for path in paths:
        Image.new("L", (28, 28), color=90).save(path)
    monkeypatch.setattr(sys, "argv", ["predict", str(checkpoint), *map(str, paths)])
    script.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows == [{"path": str(path), "digit": 6} for path in paths]
