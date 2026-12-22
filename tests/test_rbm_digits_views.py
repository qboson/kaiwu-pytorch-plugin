"""CPU checks for reversed NumPy observations in the RBM digits example."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("sklearn")
pytest.importorskip("seaborn")


@pytest.fixture
def runner_type(monkeypatch):
    """Use the example's RBM and SGD with a fixed negative batch, without a solver."""
    path = Path(__file__).resolve().parents[1] / "example/rbm_digits/rbm_digits.py"
    spec = importlib.util.spec_from_file_location("digits_views", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: None)
    monkeypatch.setattr(
        module.RestrictedBoltzmannMachine,
        "sample",
        lambda rbm, sampler: torch.zeros(1, rbm.num_nodes),
    )
    return module.RBMRunner


def test_fit_reversed_rows_matches_explicit_copy(runner_type):
    """The input row order matters when SGD uses more than one mini-batch."""
    rows = (np.arange(15, dtype=np.float32).reshape(5, 3) / 15)[::-1]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        expected = runner_type(n_components=2, n_iter=1, batch_size=2).fit(rows.copy())
        torch.random.default_generator.manual_seed(17)
        actual = runner_type(n_components=2, n_iter=1, batch_size=2).fit(rows)
    torch.testing.assert_close(actual.rbm.quadratic_coef, expected.rbm.quadratic_coef)
    torch.testing.assert_close(actual.rbm.linear_bias, expected.rbm.linear_bias)


@pytest.mark.parametrize(
    "view",
    [lambda rows: rows[:, ::-1], lambda rows: rows[:1][::-1], lambda rows: rows[::2]],
    ids=["mirrored-features", "singleton-negative-stride", "positive-stride"],
)
def test_transform_preserves_view_order(runner_type, view):
    """A singleton axis can have a negative stride even on a C-contiguous view."""
    rows = np.arange(15, dtype=np.float64).reshape(5, 3) / 15
    with torch.random.fork_rng(devices=[]):
        runner = runner_type(n_components=2, n_iter=1).fit(rows)
        features = view(rows)
        np.testing.assert_allclose(
            runner.transform(features), runner.transform(features.copy())
        )
