"""Regression tests for Gibbs sampler step-count validation."""

# pylint: disable=wrong-import-position,import-outside-toplevel,redefined-outer-name

import importlib
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("kaiwu")

src_root = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(src_root))
import kaiwu

KAIWU_SRC_PATH = str(src_root / "kaiwu")
if KAIWU_SRC_PATH not in kaiwu.__path__:
    kaiwu.__path__ = [KAIWU_SRC_PATH, *kaiwu.__path__]

BoltzmannMachine = importlib.import_module("kaiwu.torch_plugin").BoltzmannMachine


@pytest.fixture
def machine():
    """Create a small CPU Boltzmann machine for contract checks."""
    return BoltzmannMachine(num_nodes=3, device="cpu")


@pytest.mark.parametrize("num_steps", [True, 1.5])
def test_gibbs_sample_rejects_non_integer_step_counts(machine, num_steps):
    """Booleans and floats are not valid step counts."""
    visible = torch.ones((2, 1))
    with pytest.raises(TypeError, match="num_steps.*integer"):
        machine.gibbs_sample(num_steps=num_steps, s_visible=visible)


def test_gibbs_sample_rejects_negative_step_count(machine):
    """A negative step count must not silently return an unsampled state."""
    visible = torch.ones((2, 1))
    with pytest.raises(ValueError, match="num_steps.*non-negative"):
        machine.gibbs_sample(num_steps=-1, s_visible=visible)


def test_gibbs_sample_allows_zero_steps(machine):
    """Zero remains the supported initialization-only behavior."""
    visible = torch.ones((2, 1))

    samples = machine.gibbs_sample(num_steps=0, s_visible=visible)

    assert samples.shape == (2, 3)
    torch.testing.assert_close(samples[:, :1], visible)
