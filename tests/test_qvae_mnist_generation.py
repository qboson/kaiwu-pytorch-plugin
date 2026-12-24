"""Generation must interpret decoder output according to the QVAE loss."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("loss_type", ["mse", "bernoulli", "invalid"])
@pytest.mark.parametrize("entry", ["images", "samples"])
def test_generation_matches_decoder_contract(tmp_path, loss_type, entry):
    """Exercise both example entry points with a nonzero training bias."""
    script = r'''
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "example/qvae_mnist"))

def stub(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module

# Isolate dependencies unrelated to the generation behavior under test.
stub("gif", frame=lambda function: function)
stub("imageio")
transforms = stub("torchvision.transforms")
stub("torchvision", transforms=transforms)
fid = stub("torchmetrics.image.fid", FrechetInceptionDistance=object)
image = stub("torchmetrics.image", fid=fid)
stub("torchmetrics", image=image)

import kaiwu
kaiwu.__path__ = list(kaiwu.__path__) + [str(root / "src/kaiwu")]
from utils import helpers

class Model:
    config = SimpleNamespace(loss_type=sys.argv[3])
    dist_beta = 1.0
    _train_bias = torch.tensor([0.8, -0.4])
    bm = SimpleNamespace(sample=lambda sampler: torch.zeros(4, 2))

    def eval(self):
        return self

    def decoder(self, latent):
        return torch.tensor([0.0, 1.0]).expand(len(latent), -1)

model = Model()
helpers.init_qvae_sampler = lambda model: object()
if model.config.loss_type == "invalid":
    try:
        if sys.argv[4] == "images":
            helpers.generate_qvae_images(model, sys.argv[2], grid_size=2)
        else:
            helpers.generate_qvae_samples(model, 1.0, n_images=4, batch_size=4)
    except ValueError as error:
        assert "Unsupported loss type: invalid" in str(error)
    else:
        raise AssertionError("unsupported loss type was accepted")
    sys.exit(0)
expected = torch.tensor([0.0, 1.0]).expand(4, -1)
if model.config.loss_type == "bernoulli":
    expected = torch.sigmoid(expected + model._train_bias)

if sys.argv[4] == "images":
    captured = []
    helpers.plot_flattened_images_grid = lambda images, **kwargs: captured.append(images)
    actual, path = helpers.generate_qvae_images(model, sys.argv[2], grid_size=2)
    assert Path(path).name == "generated_x.png"
    torch.testing.assert_close(captured[0], expected)
else:
    actual = helpers.generate_qvae_samples(model, 1.0, n_images=4, batch_size=4)
torch.testing.assert_close(actual, expected)
'''
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", script, str(root), str(tmp_path), loss_type, entry],
        cwd=tmp_path,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
