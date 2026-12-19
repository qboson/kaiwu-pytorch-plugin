"""Relate an RBM hidden unit's activation probability to a hyperplane.

Run from the repository root with python example/run_rbm_boundary.py.
"""

from itertools import product

import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def closest_point(weight, bias):
    """Project the origin onto w @ x + b = 0 in continuous input space."""
    norm_squared = weight.dot(weight)
    if norm_squared == 0:
        raise ValueError("A constant logit has no unique decision hyperplane")
    return -bias * weight / norm_squared


@torch.no_grad()
def main():
    """Compare opposite orientations of the same decision boundary."""
    visible = torch.tensor(list(product((0.0, 1.0), repeat=2)))
    for sign in (1, -1):
        weight = sign * torch.tensor([3.0, 4.0])
        bias = -3.0 * sign
        model = RestrictedBoltzmannMachine(
            2, 1, quadratic_coef=weight[:, None],
            linear_bias=torch.tensor([0.0, 0.0, bias]), device="cpu",
        )
        point = closest_point(weight, bias)
        distance = point.norm()
        # The projection need not be a binary state. Use the four actual
        # visible states to check the conditional probabilities independently.
        off = torch.cat((visible, torch.zeros(4, 1)), dim=1)
        on = torch.cat((visible, torch.ones(4, 1)), dim=1)
        probability = model.get_hidden(visible)[:, -1]
        torch.testing.assert_close(probability, torch.sigmoid(model(off) - model(on)))
        torch.testing.assert_close(probability[2], torch.tensor(0.5))  # (1, 0)
        torch.testing.assert_close(distance, torch.tensor(0.6))
        print(f"bias={bias:+g}, distance={distance:.2f}, P(h=1 | origin)={probability[0]:.4f}")


if __name__ == "__main__":
    main()
