"""Measure ETTh1 prediction interval coverage using earlier validation residuals."""

import argparse
import json
import math
from pathlib import Path

import torch

from etth1_common import (
    DEFAULT_CHECKPOINT, DEFAULT_DATA_PATH, DEQForecaster, build_config, build_loaders,
    build_sampler,
)


def _residuals(model, loader):
    for history, target in loader:
        prediction = model(history)
        if target.ndim != 3 or prediction.shape != target.shape:
            raise ValueError("Expected matching (windows, horizon, features) tensors")
        residual = (prediction - target).abs()
        if not torch.isfinite(residual).all():
            raise ValueError("Cannot measure intervals with nonfinite forecast errors")
        if len(residual):
            yield residual.cpu()


@torch.no_grad()
def evaluate_intervals(model, validation, test, level):
    """Calibrate one two-sided radius per lead and feature, then score later windows."""
    if not 0 < level < 1:
        raise ValueError("Interval level must be strictly between 0 and 1")
    model.eval()
    batches = list(_residuals(model, validation))
    if not batches:
        raise ValueError("At least one validation window is required")
    calibration = torch.cat(batches)
    windows = len(calibration)
    radius = calibration.kthvalue(math.ceil(level * windows), dim=0).values
    covered = total = test_windows = 0
    for residual in _residuals(model, test):
        if residual.shape[1:] != radius.shape:
            raise ValueError("Validation and test forecast dimensions differ")
        covered += int((residual <= radius).sum())
        total += residual.numel()
        test_windows += len(residual)
    if not total:
        raise ValueError("At least one test window is required")
    return {"level": level, "validation_windows": windows, "test_windows": test_windows,
            "coverage": covered / total, "mean_width": 2 * radius.double().mean().item(),
            "radius": radius.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--sampler", choices=("sa", "anderson", "cim"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", type=float, default=0.9)
    args = parser.parse_args()
    if not 0 < args.level < 1:
        parser.error("--level must be strictly between 0 and 1")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    lookback, horizon = state["embed.weight"].shape[1], state["head.weight"].shape[0]
    sampler = build_sampler(args.sampler or checkpoint.get("sampler", "sa"), args.seed)
    model = DEQForecaster(lookback, horizon, sampler, build_config())
    model.load_state_dict(state)
    loaders = build_loaders(args.data_path, seq_len=lookback, pred_len=horizon)
    result = evaluate_intervals(model, loaders["val"], loaders["test"], args.level)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
