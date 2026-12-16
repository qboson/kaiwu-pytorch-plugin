"""Fit a fully observed binary Boltzmann machine by maximum pseudolikelihood."""

from itertools import product

import torch
from torch.nn import functional as F

from kaiwu.torch_plugin.bm.full_boltzmann_machine import BoltzmannMachine


def conditional_logits(model, states):
    """Log odds of each node given all its neighbors in the 0/1 Hamiltonian."""
    return states @ model.symmetrized_quadratic_coef() + model.linear_bias


def fit_observations(states, ridge=0.01):
    """Minimize mean conditional cross entropy over rows and observed nodes."""
    if states.ndim != 2 or not all(states.shape) or not ((states == 0) | (states == 1)).all():
        raise ValueError("Expected a nonempty rows-by-nodes tensor of binary observations")
    data = states.to(dtype=torch.float64, device="cpu")
    width = data.shape[1]
    model = BoltzmannMachine(width, quadratic_coef=data.new_zeros((width, width)),
                             linear_bias=data.new_zeros(width))
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=50, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(conditional_logits(model, data), data)
        loss = loss + ridge * model.quadratic_coef.triu(1).square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return model


def main():
    generator = torch.Generator().manual_seed(17)
    states = torch.tensor(list(product((0., 1.), repeat=3)), dtype=torch.float64)
    weights = states.new_tensor([[0, 2, 0], [0, 0, -2], [0, 0, 0]])
    source = BoltzmannMachine(3, quadratic_coef=weights, linear_bias=states.new_tensor([-1, 0, 1]))
    with torch.no_grad():
        probabilities = (-source(states)).softmax(dim=0)
        indices = torch.multinomial(probabilities, 2560, replacement=True, generator=generator)
    training, held_out = states[indices].split((2048, 512))
    model = fit_observations(training)
    independent = training.mean(dim=0).clamp(1e-6, 1 - 1e-6).logit().expand_as(held_out)
    with torch.no_grad():
        baseline = F.binary_cross_entropy_with_logits(independent, held_out)
        fitted = F.binary_cross_entropy_with_logits(conditional_logits(model, held_out), held_out)
    print(f"Held-out conditional NLL per node: independent={baseline:.4f}, fitted={fitted:.4f}")
    print("Learned pair couplings:")
    print(model.symmetrized_quadratic_coef().detach())


if __name__ == "__main__":
    main()
