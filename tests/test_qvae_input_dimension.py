"""Validation tests for ``AutoEncoderBase.input_dimension``."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from kaiwu.torch_plugin.quantum_ai.qvae import AutoEncoderBase, QVAE

CONFIG = SimpleNamespace(num_latent_units=2, loss_type="bernoulli")


def build(input_dimension):
    """Construct the base class with a minimal valid config."""
    return AutoEncoderBase(
        input_dimension=input_dimension, activation_fct=None, config=CONFIG
    )


def stored_dimension(input_dimension):
    """Return the normalized dimension stored by the base class."""
    return getattr(build(input_dimension), "_input_dimension")


def test_positive_integer_is_accepted():
    """A plain positive integer is stored unchanged."""
    assert stored_dimension(8) == 8


def test_numpy_integer_is_accepted():
    """Integer types from numpy are accepted like Python ints."""
    assert stored_dimension(np.int64(6)) == 6


def test_list_keeps_first_dimension():
    """A non-empty integer list still uses its first entry."""
    assert stored_dimension([4, 2]) == 4


@pytest.mark.parametrize(
    "value",
    [None, True, False, 6.0, "6", (4, 2), object(), [6.0], [True], ["6"], [4, None]],
)
def test_non_integer_dimension_raises_type_error(value):
    """Bools, floats, strings, None, tuples and bad list entries raise."""
    with pytest.raises(TypeError, match="input_dimension"):
        build(value)


@pytest.mark.parametrize("value", [0, -1, -8, [], [0], [4, -2]])
def test_non_positive_dimension_raises_value_error(value):
    """Zero, negative and empty dimensions raise a ValueError."""
    with pytest.raises(ValueError, match="input_dimension"):
        build(value)


def test_qvae_subclass_rejects_invalid_dimension_first():
    """QVAE inherits the check before it touches any config attribute."""
    with pytest.raises(ValueError, match="input_dimension"):
        QVAE(input_dimension=0, activation_fct=None, config=None)


def test_check_survives_optimized_mode():
    """``python -O`` strips asserts, so the validation must not use them."""
    code = (
        "import types\n"
        "from kaiwu.torch_plugin.quantum_ai.qvae import AutoEncoderBase\n"
        "cfg = types.SimpleNamespace(num_latent_units=2, loss_type='bernoulli')\n"
        "AutoEncoderBase(input_dimension=0, activation_fct=None, config=cfg)\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
