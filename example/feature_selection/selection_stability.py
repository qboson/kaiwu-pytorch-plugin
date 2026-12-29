"""Which readings can swap places under a two-channel budget?

Run with KPP installed. The observations are synthetic, the solver runs on
CPU, and no license activation, downloads or hardware calls are needed.
"""

from collections import Counter
from itertools import combinations

import torch
from torch import nn

from kaiwu.torch_plugin import FeatureSelectionWrapper


def readings(rows, seed):
    """Simulate centered readings. Columns 0 and 1 observe the same signal."""
    rng = torch.Generator().manual_seed(seed)
    room, outside, err_a, err_b, spare, noise = torch.randn(
        6, rows, generator=rng, dtype=torch.float64
    )
    inputs = torch.stack((room + 0.1 * err_a, room + 0.1 * err_b, outside, spare), dim=1)
    target = 2 * room - 1.4 * outside + 0.1 * noise
    return inputs, target


def fit(inputs, target):
    """Fit a ridge readout for zero-centered data using the supplied columns."""
    gram = inputs.T @ inputs / len(inputs)
    gram.diagonal().add_(0.02)
    return torch.linalg.solve(gram, inputs.T @ target / len(inputs))


class Readout(nn.Module):
    """A fixed readout so only the mask changes during calibration."""

    def __init__(self, weights):
        super().__init__()
        self.register_buffer("weights", weights)

    def forward(self, inputs):
        """Predict one score per row."""
        return inputs @ self.weights


def calibrate(sample, calibration):
    """Compare AIFS with all six pairs using the same fixed readout."""
    inputs, target = calibration
    readout = Readout(fit(*sample))
    selector = FeatureSelectionWrapper(
        readout, feature_dim=inputs.shape[1], solver="local_search",
        cardinality_k=2, min_selected_features=2, max_selected_features=2,
    ).double()
    selector.update_mask([calibration], nn.MSELoss(), max_samples=None)
    pair = tuple(selector.selected_indices().tolist())

    def error(columns):
        return (inputs[:, columns] @ readout.weights[list(columns)] - target).square().mean()

    reference = min(combinations(range(inputs.shape[1]), 2), key=error)
    return pair, reference


def select(training, calibration, repeats=32, seed=7):
    """Give each method the same bootstrap rows. Keep calibration fixed."""
    inputs, target = training
    rng = torch.Generator().manual_seed(seed)
    pairs = {"AIFS": [], "Correlation": [], "Six-pair check": []}
    for _ in range(repeats):
        rows = torch.randint(len(inputs), (len(inputs),), generator=rng)
        sample = inputs[rows], target[rows]
        pair, reference = calibrate(sample, calibration)
        pairs["AIFS"].append(pair)
        pairs["Correlation"].append(strongest_two(sample))
        pairs["Six-pair check"].append(reference)
    return pairs


def strongest_two(training):
    """Baseline: rank each channel by absolute training correlation alone."""
    inputs, target = training
    stacked = torch.column_stack((inputs, target))
    scores = torch.corrcoef(stacked.T)[-1, :-1].abs()
    return tuple(sorted(scores.topk(2).indices.tolist()))


def heldout_mse(training, test, columns):
    """Refit on training rows after dropping columns, then score new rows."""
    inputs, target = training
    weights = fit(inputs[:, columns], target)
    test_inputs, test_target = test
    return (test_inputs[:, columns] @ weights - test_target).square().mean().item()


def summarize(pairs, training, test):
    """Count coverage once per sample and average test error by pair frequency."""
    counts = Counter(pairs)
    coverage = sum(2 in pair and (0 in pair or 1 in pair) for pair in pairs)
    total = sum(n * heldout_mse(training, test, pair) for pair, n in counts.items())
    return coverage, total / len(pairs)


def calibration_check(seed=4056, repeats=32):
    """Replay identical training draws while reducing the calibration sample."""
    training = readings(256, seed)
    calibration = readings(64, seed + 1)
    test = readings(512, seed + 3)
    for size in (64, 4):
        subset = tuple(values[:size] for values in calibration)
        pairs = select(training, subset, repeats=repeats, seed=seed + 2)
        selected = pairs["AIFS"]
        matches = sum(a == b for a, b in zip(selected, pairs["Six-pair check"]))
        coverage, mse = summarize(selected, training, test)
        yield size, matches, coverage, mse


def main():
    """Compare individual selection frequencies with coverage of both signals."""
    training = readings(256, seed=1)
    results = select(training, readings(64, seed=2))
    test = readings(512, seed=3)
    print("0, 1: room probes   2: outside   3: spare")
    print("Training resamples, signal coverage and refitted test MSE")
    for name, pairs in results.items():
        coverage, mse = summarize(pairs, training, test)
        print(f"{name:15} {coverage:2}/{len(pairs)}  {mse:.5f}  {dict(Counter(pairs))}")
    print(f"All channels: {heldout_mse(training, test, (0, 1, 2, 3)):.5f}")
    print("Calibration stress case (seed 4056): rows, exact pair matches, coverage, test MSE")
    for size, matches, coverage, mse in calibration_check():
        print(f"{size:2} rows   {matches:2}/32   {coverage:2}/32   {mse:.5f}")


if __name__ == "__main__":
    main()
