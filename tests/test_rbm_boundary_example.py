"""Check the geometry and the executable RBM example."""

from pathlib import Path
import runpy

import pytest
import torch


EXAMPLE = Path(__file__).resolve().parents[1] / "example" / "run_rbm_boundary.py"


def test_hidden_unit_boundary():
    """Negating the logit preserves the projection but swaps activation sides."""
    example = runpy.run_path(str(EXAMPLE))
    example["main"]()
    project = example["closest_point"]
    weight = torch.tensor([3.0, 4.0])
    for scale in (1, -1, 2):
        point = project(scale * weight, -3.0 * scale)
        torch.testing.assert_close(point, torch.tensor([0.36, 0.48]))
    torch.testing.assert_close(project(weight, 0.0), torch.zeros_like(weight))
    with pytest.raises(ValueError, match="constant logit"):
        project(torch.zeros_like(weight), 1.0)
