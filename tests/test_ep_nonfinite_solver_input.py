"""Invalid problem coefficients should never be submitted for EP relaxation."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EquilibriumPropagation


@pytest.mark.parametrize("bad", ["input", "interlayer", "target"])
def test_nonfinite_coefficient_rejected_before_solver(bad):
    model = EquilibriumPropagation(layer_sizes=[2, 2, 1])
    inputs = torch.ones(1, 2)
    target = torch.ones(1, 1)
    sampler = Mock()
    sampler.solve.return_value = np.ones((1, 4))
    if bad == "input":
        inputs[0, 0] = float("nan")
    elif bad == "target":
        target[0, 0] = float("inf")
    else:
        with torch.no_grad():
            model.layers[1].weight[0, 0] = float("-inf")
    with pytest.raises(ValueError, match="non-finite"):
        model.equilibrate(inputs, sampler, target, beta=0.5)
    sampler.solve.assert_not_called()


def test_previous_valid_row_still_runs():
    model = EquilibriumPropagation(layer_sizes=[1, 1])
    sampler = Mock()
    sampler.solve.return_value = np.ones((1, 2))
    with pytest.raises(ValueError, match="non-finite"):
        model.equilibrate(torch.tensor([[1.], [float("nan")]]), sampler)
    sampler.solve.assert_called_once()
    assert np.isfinite(sampler.solve.call_args.args[0]).all()
