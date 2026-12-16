"""Forecast original-unit ETTh1 values from a portable QDEQ checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from etth1_common import DEFAULT_CHECKPOINT, DEQForecaster, build_config, build_sampler


def _raw_history(path, normalization, lookback):
    """Read raw observations in model order and apply the training scale."""
    if not isinstance(normalization, dict):
        raise ValueError("Raw forecasting requires a checkpoint with training normalization")
    columns = normalization.get("columns")
    mean = np.asarray(normalization.get("mean"), dtype=np.float32)
    scale = np.asarray(normalization.get("std", normalization.get("scale")), dtype=np.float32)
    if (not isinstance(columns, (tuple, list)) or not columns
            or not all(isinstance(column, str) for column in columns)
            or len(set(columns)) != len(columns) or mean.shape != (len(columns),)
            or scale.shape != mean.shape or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Checkpoint contains invalid training normalization")
    frame = pd.read_csv(path).drop(columns=["date"], errors="ignore")
    if set(frame.columns) != set(columns):
        raise ValueError(f"History columns must match {columns}")
    if len(frame) < lookback:
        raise ValueError(f"History CSV must contain at least {lookback} hourly rows")
    inputs = frame.loc[:, list(columns)].tail(lookback).to_numpy(dtype=np.float32)
    scaled = (inputs - mean) / scale
    if not np.isfinite(scaled).all():
        raise ValueError("The last history window contains nonfinite values")
    return torch.from_numpy(scaled).unsqueeze(0), columns, mean, scale


def main():
    """Load a checkpoint and predict without opening the benchmark dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sampler", choices=("sa", "anderson", "cim"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    lookback, horizon = state["embed.weight"].size(1), state["head.weight"].size(0)
    scaling = checkpoint.get("scaling", checkpoint.get("normalization"))
    history, columns, mean, scale = _raw_history(args.history_csv, scaling, lookback)
    sampler = build_sampler(args.sampler or checkpoint.get("sampler", "sa"), args.seed)
    model = DEQForecaster(lookback, horizon, sampler, build_config())
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        forecast = model(history)[0].cpu().numpy()
    raw = forecast * scale + mean
    print(json.dumps({"columns": columns, "forecast": raw.tolist()}, allow_nan=False))


if __name__ == "__main__":
    main()
