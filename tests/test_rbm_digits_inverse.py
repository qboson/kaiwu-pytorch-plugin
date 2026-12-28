"""Check the digits transformer's decoding against the model conditionals."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("seaborn")
from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def test_inverse_transform_recovers_visible_conditionals():
    path = Path(__file__).resolve().parents[1] / "example/rbm_digits/rbm_digits.py"
    spec = importlib.util.spec_from_file_location("digits_inverse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runner = module.RBMRunner.__new__(module.RBMRunner)
    runner.rbm = None
    with pytest.raises(ValueError, match="fit"):
        runner.inverse_transform([[0, 1]])
    runner.rbm = RestrictedBoltzmannMachine(3, 2).to("cpu")
    runner.device = torch.device("cpu")
    hidden = runner.transform(np.eye(3, dtype=np.float32))
    params = runner.rbm
    expected = torch.sigmoid(torch.tensor(hidden) @ params.quadratic_coef.T + params.linear_bias[:3])
    np.testing.assert_allclose(runner.inverse_transform(hidden), expected.detach().numpy(), rtol=1e-6)
    np.testing.assert_allclose(runner.inverse_transform(hidden[::-1]), expected.detach().numpy()[::-1], rtol=1e-6)
    with pytest.raises(ValueError, match="2 hidden"):
        runner.inverse_transform(np.ones((2, 3)))
