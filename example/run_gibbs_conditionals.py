"""Compare binary and spin Gibbs updates on CPU at unit temperature.

Run from the repository root with python example/run_gibbs_conditionals.py.
"""

from itertools import product

import torch

from kaiwu.torch_plugin import BoltzmannMachine


def make_model():
    """Use one attractive and one repulsive edge to the last unit."""
    return BoltzmannMachine(
        3,
        quadratic_coef=torch.tensor([[0., 0.5, 1.2], [0., 0., -0.8], [0., 0., 0.]]),
        linear_bias=torch.tensor([-0.4, 0.2, 0.3]),
        device="cpu",
    )


@torch.no_grad()
def conditional_probabilities(model, visible):
    """Clamp all but the last unit and evaluate both possible completions."""
    off = torch.cat((visible, torch.zeros_like(visible[:, :1])), dim=1)
    on = off.clone()
    on[:, -1] = 1
    energies = torch.stack((model(off), model(on)), dim=1)
    exact = torch.softmax(-energies, dim=1)[:, 1]

    weights = model.symmetrized_quadratic_coef()[:-1, -1]
    bias = model.linear_bias[-1]
    binary = torch.sigmoid(visible @ weights + bias)

    # Substituting x = (s + 1) / 2 shifts the bias as well as scaling the edges.
    coupling = weights / 4
    field = bias / 2 + coupling.sum()
    spins = 2 * visible - 1
    # Flipping the last spin from -1 to +1 changes it by two units.
    spin = torch.sigmoid(2 * (spins @ coupling + field))
    return exact, binary, spin


def main():
    """Compare the exact probabilities with one-step Gibbs frequencies."""
    model = make_model()
    visible = torch.tensor(list(product((0., 1.), repeat=2)))
    exact, binary, spin = conditional_probabilities(model, visible)
    torch.testing.assert_close(binary, exact)
    torch.testing.assert_close(spin, exact)

    # Only the last unit is free, so one sweep draws its full conditional.
    torch.manual_seed(42)
    samples = model.gibbs_sample(num_steps=1, s_visible=visible.repeat_interleave(4096, dim=0))
    frequency = samples[:, -1].reshape(len(visible), -1).mean(dim=1)
    print("visible    exact    binary   spin     sampled")
    for state, p, b, s, f in zip(visible.int().tolist(), exact, binary, spin, frequency):
        print(f"{state}     {p:.4f}   {b:.4f}   {s:.4f}   {f:.4f}")


if __name__ == "__main__":
    main()
