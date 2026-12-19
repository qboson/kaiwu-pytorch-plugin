"""Run `python example/run_variational_bounds.py` on CPU to compare two KL gaps."""

from itertools import product

import torch

from kaiwu.torch_plugin import BoltzmannMachine


@torch.no_grad()
def main():
    """Enumerate (visible, hidden) pairs for a nonuniform two-node model."""
    model = BoltzmannMachine(
        2,
        quadratic_coef=torch.tensor([[0., 1.2], [0., 0.]], dtype=torch.float64),
        linear_bias=torch.tensor([-0.4, 0.3], dtype=torch.float64),
        device="cpu",
    )
    states = torch.tensor(list(product((0, 1), repeat=2)), dtype=torch.float64)
    energy = model(states)
    log_z = torch.logsumexp(-energy, dim=0)

    # Independent fair bits approximate the entire joint distribution.
    joint = torch.full_like(energy, 0.25)
    lower_z = -(joint * (joint.log() + energy)).sum()
    joint_kl = (joint * (joint.log() - torch.log_softmax(-energy, dim=0))).sum()
    torch.testing.assert_close(log_z - lower_z, joint_kl)
    print(f"log Z: {log_z:.6f}, lower bound: {lower_z:.6f}, joint KL: {joint_kl:.6f}")
    print(f"log P(1,1): {-energy[-1] - log_z:.6f}, upper bound: {-energy[-1] - lower_z:.6f}")

    # Condition on v=1. Only the two hidden states contribute to the numerator.
    conditional = energy[states[:, 0] == 1]
    log_visible = torch.logsumexp(-conditional, dim=0) - log_z
    q = torch.tensor([0.25, 0.75], dtype=energy.dtype)
    numerator_bound = -(q * (q.log() + conditional)).sum()
    posterior_kl = (q * (q.log() - torch.log_softmax(-conditional, dim=0))).sum()
    lower_visible = numerator_bound - log_z
    torch.testing.assert_close(log_visible - lower_visible, posterior_kl)
    print(f"log P(v=1): {log_visible:.6f}, lower bound: {lower_visible:.6f}, "
          f"posterior KL: {posterior_kl:.6f}")

    # Here the joint gap exceeds the posterior gap, reversing the inequality.
    substituted = numerator_bound - lower_z
    assert substituted > log_visible
    print(f"Using both lower bounds gives {substituted:.6f}, above log P(v=1).")


if __name__ == "__main__":
    main()
