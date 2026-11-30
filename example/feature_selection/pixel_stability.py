"""Audit a fixed pixel budget on held-out Digits images using offline MAIFS."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def split_images(labels, seed, repeats):
    """Reserve the test images before drawing overlapping training subsamples."""
    train, test = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=seed
    )
    sampler = StratifiedShuffleSplit(n_splits=repeats, train_size=0.75, random_state=seed)
    subsets = [train[fit] for fit, _ in sampler.split(train, labels[train])]
    return train, test, subsets


def ridge(inputs, targets):
    """Fit multiclass least squares with unit ridge penalty and a free intercept."""
    centered = inputs - inputs.mean(axis=0)
    weights = np.linalg.solve(
        centered.T @ centered + np.eye(inputs.shape[1]), centered.T @ (targets - targets.mean(axis=0))
    )
    return weights, targets.mean(axis=0) - inputs.mean(axis=0) @ weights


def select_pixels(inputs, targets, budget):
    """Build the MAIFS objective at a dense ridge fit, then enforce the pixel budget."""
    weights, bias = ridge(inputs, targets)
    readout = nn.Linear(inputs.shape[1], targets.shape[1], dtype=torch.float64)
    with torch.no_grad():
        readout.weight.copy_(torch.from_numpy(weights.T))
        readout.bias.copy_(torch.from_numpy(bias))
    selector = FeatureSelectionWrapper(
        readout, inputs.shape[1], cardinality_k=budget,
        min_selected_features=budget, max_selected_features=budget, solver="local_search",
    ).double()
    selector.update_mask(
        [(torch.from_numpy(inputs), torch.from_numpy(targets))], nn.MSELoss(), max_samples=None
    )
    return selector.selected_indices()


def summarize_masks(selections, dimension, budget):
    """Rank by vote count (then pixel index); average pairwise Jaccard overlap."""
    counts = np.bincount(np.concatenate(selections), minlength=dimension)
    consensus = np.sort(np.argsort(-counts, kind="stable")[:budget])
    sets = [set(selection) for selection in selections]
    overlap = [len(left & right) / len(left | right) for left, right in combinations(sets, 2)]
    return consensus, counts, float(np.mean(overlap))


def run(budget=16, repeats=5, seed=42):
    """Fit masks on training data only; refit and score each final pixel set once."""
    images, labels = load_digits(return_X_y=True)
    dimension = images.shape[1]
    if not 1 <= budget <= dimension or repeats < 2:
        raise ValueError(f"budget must be in [1, {dimension}] and repeats must be at least 2")
    inputs = images / 16.0
    targets = np.eye(10)[labels]
    train, test, subsets = split_images(labels, seed, repeats)
    selections = [select_pixels(inputs[fit], targets[fit], budget) for fit in subsets]
    consensus, counts, overlap = summarize_masks(selections, dimension, budget)

    def accuracy(pixels):
        weights, bias = ridge(inputs[train][:, pixels], targets[train])
        predicted = (inputs[test][:, pixels] @ weights + bias).argmax(axis=1)
        return float(np.mean(predicted == labels[test]))

    rng = np.random.default_rng(seed)
    random_scores = [accuracy(rng.choice(dimension, budget, replace=False)) for _ in subsets]
    return {
        "seed": seed, "budget": budget, "repeats": repeats,
        "train_images": len(train), "test_images": len(test), "images_per_fit": len(subsets[0]),
        "selected_per_fit": [pixels.tolist() for pixels in selections],
        "pixel_vote_grid": counts.reshape(8, 8).tolist(), "consensus_pixels": consensus.tolist(),
        "mean_pairwise_jaccard": overlap,
        "test_accuracy": {
            "all_pixels": accuracy(np.arange(dimension)), "consensus": accuracy(consensus),
            "random_mean": float(np.mean(random_scores)), "random_runs": random_scores,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path, help="Also write the full report to this file.")
    args = parser.parse_args()
    try:
        report = run(args.budget, args.repeats, args.seed)
    except ValueError as error:
        parser.error(str(error))
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.json:
        args.json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
