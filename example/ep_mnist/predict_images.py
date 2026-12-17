"""Classify local 28x28 digit images with a trained EP MNIST checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from train_mnist import _build_model, _prepare_features, _readout, select_device, SimulatedAnnealingOptimizer


def load_image(path, *, crop=False, normalize=False):
    """Apply the same grayscale preprocessing as the MNIST training loader."""
    with Image.open(path) as image:
        if image.size != (28, 28):
            raise ValueError(f"{path}: expected a 28x28 digit image, got {image.size}")
        pixels = torch.from_numpy(np.array(image.convert("L"), dtype=np.uint8))
    features = _prepare_features(pixels.unsqueeze(0), crop=crop, normalize=normalize)
    return torch.from_numpy(features[0])


@torch.no_grad()
def predict(checkpoint_path, images, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = argparse.Namespace(**checkpoint["config"])
    config.device = device
    model = _build_model(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    sampler = SimulatedAnnealingOptimizer(**checkpoint["eval_sampler"])
    for path in images:
        inputs = load_image(path, crop=getattr(config, "crop", False),
                            normalize=getattr(config, "normalize", False)).unsqueeze(0).to(device)
        states = model.equilibrate(inputs, sampler)
        yield {"path": str(path), "digit": int(_readout(model, states).item())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for result in predict(args.checkpoint, args.images, select_device(args.device)):
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
