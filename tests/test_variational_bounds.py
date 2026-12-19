"""Compare the tutorial against direct sums of the four Boltzmann weights."""

import math
from pathlib import Path
import runpy


def test_variational_bound_directions(capsys):
    """The joint and posterior approximations affect different terms."""
    script = Path(__file__).resolve().parents[1] / "example" / "run_variational_bounds.py"
    runpy.run_path(str(script), run_name="__main__")
    output = capsys.readouterr().out

    weights = [1.0, math.exp(0.3), math.exp(-0.4), math.exp(1.1)]
    total = sum(weights)
    log_joint = math.log(weights[-1] / total)
    log_visible = math.log(sum(weights[2:]) / total)
    joint_gap = sum(math.log(total / (4 * weight)) for weight in weights) / 4
    posterior_gap = sum(
        q * math.log(q * sum(weights[2:]) / weight)
        for q, weight in zip([0.25, 0.75], weights[2:])
    )
    assert joint_gap > posterior_gap > 0
    assert f"upper bound: {log_joint + joint_gap:.6f}" in output
    assert f"lower bound: {log_visible - posterior_gap:.6f}" in output
    assert f"gives {log_visible - posterior_gap + joint_gap:.6f}" in output
