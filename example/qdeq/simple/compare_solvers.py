"""Compare two QDEQ forward solvers on identical ETTh1 forecast windows."""

import argparse
import json
from pathlib import Path

import torch

from etth1_common import (
    DEFAULT_CHECKPOINT, DEFAULT_DATA_PATH, DEQForecaster, build_config, build_loaders,
    build_sampler,
)


@torch.no_grad()
def compare(reference, candidate, loader, max_windows=None):
    """Measure paired prediction disagreement alongside each model's target error."""
    if max_windows is not None and max_windows < 1:
        raise ValueError("max_windows must be positive")
    reference.eval()
    candidate.eval()
    windows = elements = wins = ties = 0
    reference_sse = candidate_sse = disagreement_sse = largest_difference = 0.0
    for history, target in loader:
        if max_windows is not None:
            remaining = max_windows - windows
            history, target = history[:remaining], target[:remaining]
        ref, pred = reference(history).double(), candidate(history).double()
        if ref.shape != target.shape or pred.shape != target.shape:
            raise ValueError("Solver forecasts and targets must have identical shapes")
        target = target.double()
        ref_error = (ref - target).square().flatten(1).sum(dim=1)
        pred_error = (pred - target).square().flatten(1).sum(dim=1)
        delta = pred - ref
        reference_sse += ref_error.sum().item()
        candidate_sse += pred_error.sum().item()
        disagreement_sse += delta.square().sum().item()
        largest_difference = max(largest_difference, delta.abs().max().item())
        wins += (pred_error < ref_error).sum().item()
        ties += (pred_error == ref_error).sum().item()
        windows += len(history)
        elements += target.numel()
        if windows == max_windows:
            break
    if elements == 0:
        raise ValueError("The comparison requires at least one test window")
    return {
        "windows": windows, "reference_mse": reference_sse / elements,
        "candidate_mse": candidate_sse / elements, "candidate_wins": wins, "ties": ties,
        "prediction_rmse": (disagreement_sse / elements) ** 0.5,
        "maximum_prediction_difference": largest_difference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--reference", choices=("anderson", "sa", "cim"), default="anderson")
    parser.add_argument("--candidate", choices=("anderson", "sa", "cim"), default="sa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-windows", type=int, help="compare only the first N test windows")
    args = parser.parse_args()
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be positive")
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["state_dict"]
    lookback, horizon = state["embed.weight"].size(1), state["head.weight"].size(0)
    loader = build_loaders(args.data_path, seq_len=lookback, pred_len=horizon)["test"]

    def restore(name):
        model = DEQForecaster(lookback, horizon, build_sampler(name, args.seed), build_config())
        model.load_state_dict(state)
        return model

    report = compare(restore(args.reference), restore(args.candidate), loader, args.max_windows)
    print(json.dumps({"reference": args.reference, "candidate": args.candidate, **report},
                     allow_nan=False))


if __name__ == "__main__":
    main()
