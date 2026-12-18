"""Validation tests for the splitting options of ``PrecisionSplitExplorer``."""

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import PrecisionSplitExplorer


def build(**kwargs):
    """Construct an explorer with the required bit limit and option overrides."""
    return PrecisionSplitExplorer(max_bits=16, **kwargs)


def test_defaults_are_kept():
    """The default options stay None/None/True."""
    explorer = build()
    assert explorer.min_increment is None
    assert explorer.penalty is None
    assert explorer.round_to_increment is True


@pytest.mark.parametrize("value", [1, 0.5, 2.5, np.float32(0.25), np.float64(3.0)])
def test_valid_min_increment_is_stored(value):
    """Positive finite increments are accepted as given."""
    assert build(min_increment=value).min_increment == value


@pytest.mark.parametrize("value", [0, 0.0, -1, -0.5, float("nan"), float("inf")])
def test_invalid_min_increment_raises_value_error(value):
    """Non-positive or non-finite increments fail with a message naming it."""
    with pytest.raises(ValueError, match="min_increment"):
        build(min_increment=value)


@pytest.mark.parametrize("value", [True, False, "1", [1], object()])
def test_non_numeric_min_increment_raises_type_error(value):
    """Wrong types, including bools, are rejected for the increment."""
    with pytest.raises(TypeError, match="min_increment"):
        build(min_increment=value)


@pytest.mark.parametrize("value", [0, 1, 2.5, np.float32(0.25)])
def test_valid_penalty_is_stored(value):
    """Finite non-negative penalties are accepted as given."""
    assert build(penalty=value).penalty == value


@pytest.mark.parametrize("value", [-1, -0.1, float("nan"), float("inf")])
def test_invalid_penalty_raises_value_error(value):
    """Negative or non-finite penalties fail with a message naming it."""
    with pytest.raises(ValueError, match="penalty"):
        build(penalty=value)


@pytest.mark.parametrize("value", [True, False, "0", [0], object()])
def test_non_numeric_penalty_raises_type_error(value):
    """Wrong types, including bools, are rejected for the penalty."""
    with pytest.raises(TypeError, match="penalty"):
        build(penalty=value)


@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
def test_bool_round_to_increment_is_accepted(value):
    """Python and numpy booleans are normalized to a plain bool."""
    stored = build(round_to_increment=value).round_to_increment
    assert stored is bool(value)


@pytest.mark.parametrize("value", [1, 0, 1.0, "yes", None, [True]])
def test_non_bool_round_to_increment_raises_type_error(value):
    """Truthy integers and strings no longer pass as the rounding flag."""
    with pytest.raises(TypeError, match="round_to_increment"):
        build(round_to_increment=value)


@pytest.mark.parametrize("value", [True, False])
def test_bool_precision_step_is_rejected(value):
    """A bool is not a valid integer precision step."""
    with pytest.raises(TypeError, match="precision_step"):
        build(precision_step=value)
