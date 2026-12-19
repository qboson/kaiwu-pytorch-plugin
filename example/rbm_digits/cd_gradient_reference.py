"""Compare expected CD-k updates with the exact likelihood gradient in a two-bit RBM."""

import argparse
from itertools import product

import torch

from kaiwu.torch_plugin.bm.restricted_boltzmann_machine import RestrictedBoltzmannMachine


def compare_updates(steps):
    """Return exact weight updates and the finite-chain error at each requested step."""
    if not steps or min(steps) < 1:
        raise ValueError("Gibbs step counts must be positive")
    weights = torch.tensor([[2.0, -1.4], [-0.6, 1.8]], dtype=torch.float64)
    bias = torch.tensor([-0.8, 0.3, 0.1, -0.7], dtype=torch.float64)
    rbm = RestrictedBoltzmannMachine(2, 2, quadratic_coef=weights, linear_bias=bias)
    bits = torch.tensor(list(product((0, 1), repeat=2)), dtype=torch.float64)
    states = torch.cat((bits.repeat_interleave(4, dim=0), bits.repeat(4, 1)), dim=1)
    scores = -rbm(states).reshape(4, 4)  # rows are visible, columns are hidden
    log_visible = scores.logsumexp(dim=1) - scores.flatten().logsumexp(dim=0)
    data = torch.tensor([0.55, 0, 0, 0.45], dtype=torch.float64)
    exact, = torch.autograd.grad(data @ log_visible, rbm.quadratic_coef)

    with torch.no_grad():
        hidden_given_visible = scores.softmax(dim=1)
        transition = hidden_given_visible @ scores.softmax(dim=0).T
        hidden_mean = hidden_given_visible @ bits
        positive = bits.T @ (data[:, None] * hidden_mean)
        rows = []
        for k in steps:
            visible_after_k = data @ torch.linalg.matrix_power(transition, k)
            update = positive - bits.T @ (visible_after_k[:, None] * hidden_mean)
            rows.append((k, update, (update - exact).norm().item()))
    return exact, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()
    if min(args.steps) < 1:
        parser.error("--steps requires positive integers")
    exact, rows = compare_updates(args.steps)
    print("Exact log-likelihood weight gradient:")
    print(exact)
    for k, update, error in rows:
        print(f"CD-{k} expected weight update (Frobenius error {error:.8g}):")
        print(update)


if __name__ == "__main__":
    main()
