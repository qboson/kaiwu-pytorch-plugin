"""Train a one-output EP classifier on synthetic data with an exact CPU sampler."""

import argparse
import json

import numpy as np
import torch

from kaiwu.torch_plugin import EquilibriumPropagation


class TwoStateSampler:
    """Enumerate the two output states with the auxiliary spin fixed to +1."""

    @staticmethod
    def solve(_ising_matrix):
        return np.array([[-1.0, 1.0], [1.0, 1.0]])


def _binary_split(count, generator):
    """Draw two features per row, with only the first correlated with its label."""
    targets = (2 * (torch.arange(count, device="cpu") % 2) - 1).float().view(-1, 1)
    inputs = torch.randn(count, 2, generator=generator, device="cpu", dtype=torch.float32)
    inputs[:, :1] = targets + 0.3 * inputs[:, :1]
    order = torch.randperm(count, generator=generator, device="cpu")
    return inputs[order], targets[order]


@torch.no_grad()
def _accuracy(model, sampler, inputs, targets):
    states = model.equilibrate(inputs, sampler)
    return (states[-1] == targets).float().mean().item()


def run_example(seed=0, steps=12):
    """Apply full-batch EP updates and measure accuracy on a separate split."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    train_inputs, train_targets = _binary_split(32, generator)
    test_inputs, test_targets = _binary_split(64, generator)
    with torch.random.fork_rng(devices=[]):
        model = EquilibriumPropagation(layer_sizes=(2, 1), device="cpu")
    with torch.no_grad():
        model.layers[0].weight.zero_()
    sampler = TwoStateSampler()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    beta = 1.0
    before = _accuracy(model, sampler, test_inputs, test_targets)
    for _ in range(steps):
        free = model.equilibrate(train_inputs, sampler)
        nudged = model.equilibrate(train_inputs, sampler, train_targets, beta)
        optimizer.zero_grad()
        model.objective(train_inputs, free, nudged, beta).backward()
        optimizer.step()
    return {
        "train_examples": len(train_inputs),
        "test_examples": len(test_inputs),
        "steps": steps,
        "test_accuracy_before": before,
        "test_accuracy_after": _accuracy(model, sampler, test_inputs, test_targets),
    }


def main():
    """Print the held-out test results from an offline CPU run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    print(json.dumps(run_example(seed=args.seed, steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
