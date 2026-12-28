"""Executable check of QDEQ's equilibrium and implicit gradient on a known map.

``example/qdeq`` trains on ETTh1, which mixes a dataset, a forecasting model
and a solver choice. This script strips that away: the weight-tied layer is
the scalar map ``f(z, x) = slope * z + x`` with ``slope = 0.5`` and
``x = 1.5``, whose fixed point is exactly ``z* = x / (1 - slope) = 3`` and
whose derivative with respect to the slope is ``x / (1 - slope) ** 2 = 6``.

With one search direction, two coefficient bits and an exact Ising enumerator
standing in for Kaiwu SA or CIM, the script checks three things end to end:

1. the forward solve lands on the analytic equilibrium;
2. ``loss.backward()`` returns the implicit-function gradient, including a
   ``QDEQ.last_jac_loss`` term added to the external training loss;
3. one ``SGD`` step moves the slope by exactly ``-learning_rate * gradient``.

It uses only the public ``QDEQ`` API and the installed SDK conversion helper,
runs on CPU with synthetic input and needs no remote solver or license:

    python example/qdeq/simple/equilibrium_check.py
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin import QDEQ, QDEQConfig

SLOPE = 0.5
INPUT_VALUE = 1.5
JAC_LOSS_WEIGHT = 0.5
LEARNING_RATE = 0.01


class ExactIsingSampler:
    """Enumerate every spin assignment to maximise ``s^T J s`` exactly.

    ``QDEQ`` forwards each encoded coefficient problem to ``sampler.solve``
    and decodes every returned row. With two coefficient bits the problem has
    only two spins, so the full pool is returned, mirroring a Kaiwu optimizer.
    """

    def solve(self, ising_matrix: np.ndarray) -> np.ndarray:
        """Return all spin rows sorted by decreasing ``s^T J s``.

        Args:
            ising_matrix: Symmetric ``(n + 1, n + 1)`` Ising matrix with the
                auxiliary spin last.

        Returns:
            np.ndarray: ``(2 ** n, n + 1)`` ``+-1`` spin rows.
        """
        matrix = np.asarray(ising_matrix, dtype=np.float64)
        num_spins = matrix.shape[0] - 1
        codes = np.arange(2**num_spins, dtype=np.int64)[:, None]
        bits = (codes >> np.arange(num_spins, dtype=np.int64)) & 1
        spins = 1.0 - 2.0 * bits
        rows = np.concatenate([spins, np.ones((spins.shape[0], 1))], axis=1)
        energy = np.einsum("bi,ij,bj->b", rows, matrix, rows)
        return rows[np.argsort(-energy, kind="stable")]

    def ground_state(self, ising_matrix: np.ndarray) -> np.ndarray:
        """Return the single best spin row for ``ising_matrix``."""
        return self.solve(ising_matrix)[0]


class ScalarLinearMap(nn.Module):
    """The weight-tied layer ``f(z, x) = slope * z + x``."""

    def __init__(self, slope: float = SLOPE) -> None:
        super().__init__()
        self.slope = nn.Parameter(torch.tensor(float(slope)))

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Apply the scalar map to ``z`` with input ``x``."""
        return self.slope * z + x

    def slope_value(self) -> float:
        """Return the current slope as a Python float."""
        return float(self.slope.detach())


def analytic_slope_gradient(z_value: float, jac_loss: float) -> tuple[float, float]:
    """Return the analytic implicit gradient split into its two parts.

    Args:
        z_value: Equilibrium value ``z*`` of the current forward pass.
        jac_loss: Value stored in ``QDEQ.last_jac_loss``.

    Returns:
        tuple[float, float]: the ``z ** 2`` loss gradient
        ``2 * z * dz*/dslope`` and the regulariser gradient
        ``2 * jac_loss / SLOPE`` (the probes are constants for the slope).
    """
    dz_dslope = INPUT_VALUE / (1.0 - SLOPE) ** 2
    base_gradient = 2.0 * z_value * dz_dslope
    jac_gradient = 2.0 * jac_loss / SLOPE
    return base_gradient, jac_gradient


def build_model() -> tuple[ScalarLinearMap, QDEQ]:
    """Build the layer and its QDEQ wrapper with one direction and two bits."""
    layer = ScalarLinearMap(SLOPE)
    config = QDEQConfig(
        f_thres=30,
        f_eps=1e-6,
        b_thres=25,
        b_eps=1e-8,
        num_basis=1,
        coeff_bits=2,
        coeff_range=2.0,
        jac_loss_vecs=1,
    )
    return layer, QDEQ(layer, ExactIsingSampler(), config)


def run_check(seed: int = 0) -> dict[str, Any]:
    """Run one forward, backward and SGD step and return the measured values.

    Args:
        seed: Seed for the single Hutchinson probe inside ``last_jac_loss``.

    Returns:
        dict: Measured and analytic values used by the tests.
    """
    torch.manual_seed(seed)
    layer, model = build_model()
    model.train()
    inputs = torch.full((1,), INPUT_VALUE)
    equilibrium = model(inputs)
    jac_loss = model.last_jac_loss
    if jac_loss is None:
        raise RuntimeError("QDEQ did not populate last_jac_loss in training mode")

    loss = equilibrium.square() + JAC_LOSS_WEIGHT * jac_loss
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    optimizer.zero_grad()
    loss.backward()
    gradient = float(layer.slope.grad)
    base_gradient, jac_gradient = analytic_slope_gradient(
        float(equilibrium.detach()), float(jac_loss.detach())
    )
    expected_gradient = base_gradient + JAC_LOSS_WEIGHT * jac_gradient
    slope_before = layer.slope_value()
    expected_slope = slope_before - LEARNING_RATE * expected_gradient
    optimizer.step()
    stats = model.get_last_stats()
    return {
        "equilibrium": float(equilibrium.detach()),
        "jac_loss": float(jac_loss.detach()),
        "gradient": gradient,
        "expected_gradient": expected_gradient,
        "slope_before": slope_before,
        "slope_after": layer.slope_value(),
        "expected_slope": expected_slope,
        "forward_steps": float(stats.get("forward_nstep", float("nan"))),
        "forward_residual": float(stats.get("forward_residual", float("nan"))),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the check, print the comparison and return non-zero on mismatch."""
    parser = argparse.ArgumentParser(description="QDEQ equilibrium and gradient check")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = run_check(args.seed)
    analytic_equilibrium = INPUT_VALUE / (1.0 - SLOPE)
    checks = {
        "equilibrium": math.isclose(
            result["equilibrium"], analytic_equilibrium, rel_tol=1e-5, abs_tol=1e-6
        ),
        "gradient": math.isclose(
            result["gradient"],
            result["expected_gradient"],
            rel_tol=1e-4,
            abs_tol=1e-5,
        ),
        "sgd_step": math.isclose(
            result["slope_after"], result["expected_slope"], rel_tol=1e-5, abs_tol=1e-6
        ),
    }
    print(
        f"equilibrium z*: {result['equilibrium']:.6f} "
        f"(analytic {analytic_equilibrium:.6f})"
    )
    print(
        f"forward steps: {result['forward_steps']:.0f}, "
        f"residual: {result['forward_residual']:.2e}"
    )
    print(f"last_jac_loss: {result['jac_loss']:.6f}")
    print(
        f"implicit gradient: {result['gradient']:.6f} "
        f"(analytic {result['expected_gradient']:.6f})"
    )
    print(
        f"SGD step: slope {result['slope_before']:.6f} -> {result['slope_after']:.6f} "
        f"(expected {result['expected_slope']:.6f})"
    )
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    print("OK: equilibrium, implicit gradient and one SGD step match the analytic values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
