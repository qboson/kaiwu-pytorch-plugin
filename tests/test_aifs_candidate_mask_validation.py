"""Regression tests for binary candidate mask validation in FeatureSelectionWrapper."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import warnings

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.optimization import plugin
from kaiwu.torch_plugin.optimization.plugin import (
    FeatureSelectionWrapper,
    _validate_binary_mask,
)


def _make_selector(
    feature_dim: int = 4,
    *,
    min_selected: int = 1,
    max_selected: int = 3,
    max_support_changes: int | None = None,
    ema_decay: float | None = None,
) -> FeatureSelectionWrapper:
    """Build a minimal FeatureSelectionWrapper for mask-validation tests."""
    return FeatureSelectionWrapper(
        nn.Linear(feature_dim, 1, bias=False),
        feature_dim=feature_dim,
        min_selected_features=min_selected,
        max_selected_features=max_selected,
        max_support_changes=max_support_changes,
        ema_decay=ema_decay,
    )


class _BrokenArrayLike:
    """Array-like stub whose ``__array__`` raises TypeError."""

    def __array__(self, dtype=None):
        """Raise TypeError to simulate a broken NumPy array protocol."""
        del dtype
        raise TypeError("broken array conversion")

    def describe(self) -> str:
        """Return a static description for test diagnostics."""
        return "broken-array-like"


def _zero_qubo(feature_dim: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Return zero quadratic and linear QUBO terms of the given size."""
    return np.zeros((feature_dim, feature_dim), dtype=float), np.zeros(
        feature_dim, dtype=float
    )


@pytest.mark.parametrize(
    "valid_mask",
    [
        np.array([1, 0, 1, 0], dtype=int),
        np.array([1, 0, 1, 0], dtype=np.int8),
        np.array([1, 0, 1, 0], dtype=np.uint8),
        np.array([1, 0, 1, 0], dtype=np.uint64),
        np.array([True, False, True, False], dtype=bool),
        np.array([1.0, 0.0, 1.0, -0.0], dtype=np.float32),
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64),
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float16),
        np.ma.masked_array([1, 0, 1, 0], mask=[False, False, False, False]),
        [1, 0, 1, 0],
        (True, False, True, False),
        [1.0, 0.0, 1.0, 0.0],
        np.array([True, 0, 1.0, Fraction(0, 1)], dtype=object),
        np.array(
            [np.bool_(True), Fraction(0, 1), Fraction(1, 1), np.int64(0)],
            dtype=object,
        ),
        torch.tensor([1, 0, 1, 0], dtype=torch.int64),
        torch.tensor([1, 0, 1, 0], dtype=torch.uint64),
        torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.bfloat16),
        torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32, requires_grad=True),
        torch.tensor([True, False, True, False], dtype=torch.bool),
        [
            torch.tensor(1.0, requires_grad=True),
            torch.tensor(0.0),
            torch.tensor(1.0, requires_grad=True),
            torch.tensor(0.0),
        ],
        (
            torch.tensor(1.0, dtype=torch.bfloat16),
            torch.tensor(0.0, dtype=torch.bfloat16),
            torch.tensor(1.0, dtype=torch.bfloat16),
            torch.tensor(0.0, dtype=torch.bfloat16),
        ),
        np.array([1, 9, 0, 9, 1, 9, 0], dtype=int)[::2],
    ],
)
def test_project_accepts_valid_exact_binary_masks(valid_mask) -> None:
    """Exact 0/1 masks across bool, int, float, Fraction, MaskedArray, and Tensor pass."""
    selector = _make_selector(feature_dim=4, min_selected=1, max_selected=3)
    quadratic, linear = _zero_qubo(4)

    # pylint: disable=protected-access
    projected = selector._project_selected_feature_count(valid_mask, quadratic, linear)

    assert projected.dtype == np.dtype(int)
    assert projected.flags.writeable
    assert np.array_equal(projected, np.array([1, 0, 1, 0], dtype=int))


def test_project_does_not_mutate_caller_array_and_handles_readonly_input() -> None:
    """Upper-bound projection returns a fresh copy and handles read-only arrays cleanly."""
    selector = _make_selector(feature_dim=4, min_selected=1, max_selected=1)
    quadratic, linear = _zero_qubo(4)
    readonly_mask = np.array([1, 1, 1, 0], dtype=int)
    readonly_mask.flags.writeable = False

    # pylint: disable=protected-access
    projected = selector._project_selected_feature_count(readonly_mask, quadratic, linear)

    assert int(projected.sum()) == 1
    assert projected is not readonly_mask
    assert np.array_equal(readonly_mask, np.array([1, 1, 1, 0], dtype=int))


@pytest.mark.parametrize(
    "empty_mask",
    [
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([False, False, False, False], dtype=bool),
        torch.zeros(4, dtype=torch.float32),
    ],
)
def test_project_enforces_lower_bound_using_qubo_objective(empty_mask) -> None:
    """Lower-bound projection adds the lowest-objective features up to min_selected."""
    selector = _make_selector(feature_dim=4, min_selected=2, max_selected=3)
    quadratic = np.zeros((4, 4), dtype=float)
    linear = np.array([3.0, -5.0, 1.0, -2.0], dtype=float)

    # pylint: disable=protected-access
    projected = selector._project_selected_feature_count(empty_mask, quadratic, linear)

    assert projected.dtype == np.dtype(int)
    assert np.array_equal(projected, np.array([0, 1, 0, 1], dtype=int))


@pytest.mark.parametrize(
    "bad_mask",
    [
        [0.5, 1.0, 0.0, 1.0],
        [1.5, 0.0, 1.0, 0.0],
        [-0.5, 1.0, 0.0, 1.0],
        [0.0, 0.999999, 1.0, 0.0],
        [0.0, 1.000001, 1.0, 0.0],
        [0, 1, 0.0, 10**400],
        [-1, 0, 1, 2**63],
        np.array([np.nextafter(0.0, 1.0), 1.0, 0.0, 0.0], dtype=np.float64),
        np.array([np.nextafter(1.0, 2.0), 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.5, 1.5, 0.0, 1.0], dtype=np.float32),
        np.array([0.0, np.nan, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, np.inf, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, -np.inf, 1.0, 0.0], dtype=np.float64),
        np.array([-1, 0, 1, 0], dtype=int),
        np.array([0, 2, 1, 0], dtype=int),
        np.array([0, 1, 0, 2**63], dtype=np.uint64),
        np.ma.masked_array([1, 0, 1, 0], mask=[False, True, False, False]),
        np.ma.masked_array([1, 1, 1, 0], mask=[False, True, False, False]),
        np.ma.masked_array([1, 2, 1, 0], mask=[False, True, False, False]),
        np.ma.masked_array([1, 0, 1, 0], mask=[True, True, True, True]),
        np.array([0, 1, 0, 2**100], dtype=object),
        np.array([0, 1, Fraction(1, 2), 0], dtype=object),
        np.array([0, 1, Fraction(10**400 + 1, 10**400), 0], dtype=object),
        np.array([0, 1, Fraction(-1, 10**400), 0], dtype=object),
        np.array([0, 1, Fraction(1, 10**400), 0], dtype=object),
        np.array([0, 1, float("nan"), 0], dtype=object),
        np.array([0, 1, Decimal("1"), 0], dtype=object),
        np.array([0, 1, None, 0], dtype=object),
        np.array([0, 1, "1", 0], dtype=object),
        np.array([0, 1, 1 + 0j, 0], dtype=object),
        np.array([0 + 0j, 1 + 0j, 0 + 0j, 1 + 0j], dtype=np.complex128),
        np.array(["0", "1", "0", "1"]),
        np.array([b"0", b"1", b"0", b"1"]),
        np.array([np.datetime64("2026-01-01")] * 4),
        torch.tensor([0.5, 1.0, 0.0, 1.0], dtype=torch.float32),
        torch.tensor([0.5, 1.0, 0.0, 1.0], dtype=torch.bfloat16),
        torch.tensor([0.0, 1.0, 6e-8, 0.0], dtype=torch.float16),
        torch.tensor([0, 1, 0, 2**63], dtype=torch.uint64),
        torch.tensor([0.0, float("nan"), 1.0, 0.0], dtype=torch.float32),
        torch.tensor([0 + 0j, 1 + 0j, 0 + 0j, 1 + 0j], dtype=torch.complex64),
        [
            torch.tensor(0.5, requires_grad=True),
            torch.tensor(0.0),
            torch.tensor(1.0),
            torch.tensor(0.0),
        ],
        [
            torch.tensor(0.5, dtype=torch.bfloat16),
            torch.tensor(0.0, dtype=torch.bfloat16),
            torch.tensor(1.0, dtype=torch.bfloat16),
            torch.tensor(0.0, dtype=torch.bfloat16),
        ],
        [
            torch.tensor(1 + 0j, dtype=torch.complex64),
            torch.tensor(0 + 0j, dtype=torch.complex64),
            torch.tensor(1 + 0j, dtype=torch.complex64),
            torch.tensor(0 + 0j, dtype=torch.complex64),
        ],
    ],
)
def test_project_rejects_non_binary_masks_without_truncation(bad_mask) -> None:
    """Fractional, masked, non-finite, complex, string, and out-of-range masks fail."""
    selector = _make_selector(feature_dim=4, min_selected=1, max_selected=3)
    quadratic, linear = _zero_qubo(4)

    with pytest.raises(
        ValueError, match="candidate_mask must contain only binary 0/1 values"
    ):
        # pylint: disable=protected-access
        selector._project_selected_feature_count(bad_mask, quadratic, linear)


@pytest.mark.parametrize(
    "bad_shape_mask",
    [
        0,
        None,
        "0101",
        [],
        [0, 1, 0],
        [0, 1, 0, 1, 0],
        [[0, 1, 0, 1]],
        [[0, 1], [0, 1]],
        [[0], [1, 0]],
        [[0], [1], [0], [1]],
        [[0], [1, 2], [0], [1]],
        [torch.tensor([1, 0]), torch.tensor([1, 0]), torch.tensor([1, 0]), torch.tensor([1, 0])],
        np.ma.masked_array([1, 0], mask=[False, True]),
        np.ma.masked_array([[1, 0], [1, 0]], mask=[[False, True], [False, False]]),
        _BrokenArrayLike(),
        (x for x in (1, 0, 1, 0)),
        torch.tensor(1),
        torch.tensor([[1, 0, 1, 0]]),
    ],
)
def test_project_rejects_wrong_shape_masks(bad_shape_mask) -> None:
    """Masks with wrong rank, length, scalar value, or ragged nesting raise ValueError."""
    selector = _make_selector(feature_dim=4, min_selected=1, max_selected=3)
    quadratic, linear = _zero_qubo(4)

    with pytest.raises(ValueError, match=r"candidate_mask must have shape \(4,\)"):
        # pylint: disable=protected-access
        selector._project_selected_feature_count(bad_shape_mask, quadratic, linear)


@pytest.mark.parametrize("max_support_changes", [None, 0, 1])
@pytest.mark.parametrize(
    ("bad_solver_output", "expected_pattern"),
    [
        (
            np.array([0.5, 1.5, 0.0, 1.0], dtype=np.float64),
            "must contain only binary 0/1 values",
        ),
        (
            np.array([0.0, np.nan, 1.0, 0.0], dtype=np.float64),
            "must contain only binary 0/1 values",
        ),
        (
            np.ma.masked_array([1, 0, 1, 0], mask=[False, True, False, False]),
            "must contain only binary 0/1 values",
        ),
        (
            np.array([0, 1, 0], dtype=int),
            r"must have shape \(4,\)",
        ),
    ],
)
def test_update_mask_rejects_invalid_solver_mask_and_preserves_state(
    monkeypatch, max_support_changes, bad_solver_output, expected_pattern
) -> None:
    """update_mask rejects non-binary/wrong-shape solver output even with support cap."""

    def fake_solve_qubo(
        quadratic_matrix: np.ndarray,
        linear_vector: np.ndarray,
        initial_state: np.ndarray,
        solver: str,
        **solver_kwargs: object,
    ) -> np.ndarray:
        del quadratic_matrix, linear_vector, initial_state, solver, solver_kwargs
        return bad_solver_output

    monkeypatch.setattr(plugin, "solve_qubo", fake_solve_qubo)

    selector = _make_selector(
        feature_dim=4,
        min_selected=1,
        max_selected=3,
        max_support_changes=max_support_changes,
    )
    original_mask = selector.mask.detach().clone()
    loader = [(torch.tensor([[1.0, 2.0, 3.0, 4.0]]), torch.tensor([[0.0]]))]

    with pytest.raises(ValueError, match=expected_pattern):
        selector.update_mask(loader, nn.MSELoss())

    assert torch.equal(selector.mask, original_mask)


@pytest.mark.parametrize(
    "corrupted_mask",
    [
        torch.tensor([0.5, 1.5, 0.0, 1.0], dtype=torch.float32),
        torch.tensor([0.0, float("nan"), 1.0, 0.0], dtype=torch.float32),
    ],
)
@pytest.mark.parametrize("max_support_changes", [None, 1])
def test_update_mask_fails_fast_when_current_mask_is_non_binary(
    monkeypatch, corrupted_mask, max_support_changes
) -> None:
    """Corrupted self.mask fails at update_mask entry before derivatives or solver run."""
    solver_calls = 0

    def fake_solve_qubo(*args, **kwargs) -> np.ndarray:
        nonlocal solver_calls
        del args, kwargs
        solver_calls += 1
        return np.array([1, 0, 1, 0])

    monkeypatch.setattr(plugin, "solve_qubo", fake_solve_qubo)

    selector = _make_selector(
        feature_dim=4,
        min_selected=1,
        max_selected=3,
        max_support_changes=max_support_changes,
        ema_decay=0.5,
    )
    with torch.no_grad():
        selector.mask.copy_(corrupted_mask)
    before = selector.mask.detach().clone()
    loader = [(torch.tensor([[1.0, 2.0, 3.0, 4.0]]), torch.tensor([[0.0]]))]

    with pytest.raises(
        ValueError, match="current_mask must contain only binary 0/1 values"
    ):
        selector.update_mask(loader, nn.MSELoss())

    assert solver_calls == 0
    # pylint: disable=protected-access
    assert selector._gradient_ema is None
    assert selector._hessian_ema is None
    assert torch.equal(selector.mask, before) or (
        torch.isnan(selector.mask).equal(torch.isnan(before))
    )


@pytest.mark.parametrize(
    "valid_solver_output",
    [
        np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64),
        np.array([True, False, True, False], dtype=bool),
    ],
)
def test_update_mask_accepts_exact_float_and_bool_solver_outputs(
    monkeypatch, valid_solver_output
) -> None:
    """update_mask accepts exact 0/1 float and bool solver outputs and stores them."""

    def fake_solve_qubo(*args, **kwargs) -> np.ndarray:
        del args, kwargs
        return valid_solver_output

    monkeypatch.setattr(plugin, "solve_qubo", fake_solve_qubo)

    selector = _make_selector(feature_dim=4, min_selected=1, max_selected=3)
    loader = [(torch.tensor([[1.0, 2.0, 3.0, 4.0]]), torch.tensor([[0.0]]))]

    selected = selector.update_mask(loader, nn.MSELoss())

    assert selected.dtype == np.dtype(int)
    assert np.array_equal(selected, np.array([1, 0, 1, 0], dtype=int))
    assert torch.equal(selector.mask, torch.tensor([1.0, 0.0, 1.0, 0.0]))


def test_limit_support_changes_validates_both_masks_and_shapes() -> None:
    """_limit_support_changes rejects non-binary values and wrong shapes on both inputs."""
    quadratic, linear = _zero_qubo(4)

    with pytest.raises(
        ValueError, match="proposed_mask must contain only binary 0/1 values"
    ):
        # pylint: disable=protected-access
        FeatureSelectionWrapper._limit_support_changes(
            np.array([1, 1, 1, 1]),
            np.array([0.5, 1.5, 0.0, 1.0]),
            quadratic,
            linear,
            max_changes=1,
        )

    with pytest.raises(
        ValueError, match="current_mask must contain only binary 0/1 values"
    ):
        # pylint: disable=protected-access
        FeatureSelectionWrapper._limit_support_changes(
            np.array([0.5, 1.0, 1.0, 1.0]),
            np.array([0, 1, 0, 1]),
            quadratic,
            linear,
            max_changes=1,
        )

    with pytest.raises(ValueError, match=r"current_mask must have shape \(4,\)"):
        # pylint: disable=protected-access
        FeatureSelectionWrapper._limit_support_changes(
            np.array([1, 1, 1]),
            np.array([0, 1, 0, 1]),
            quadratic,
            linear,
            max_changes=1,
        )

    with pytest.raises(ValueError, match=r"proposed_mask must have shape \(4,\)"):
        # pylint: disable=protected-access
        FeatureSelectionWrapper._limit_support_changes(
            np.array([1, 1, 1, 1]),
            np.array([0, 1, 0]),
            quadratic,
            linear,
            max_changes=1,
        )


def test_limit_support_changes_branches_with_readonly_float_bool_and_tensor() -> None:
    """_limit_support_changes handles within-limit, capped, and zero-change paths cleanly."""
    quadratic = np.zeros((4, 4), dtype=float)
    linear = np.array([5.0, 1.0, 3.0, 0.0], dtype=float)

    readonly_current = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    readonly_current.flags.writeable = False
    proposed_within = np.array([False, True, True, True], dtype=bool)

    # pylint: disable=protected-access
    within = FeatureSelectionWrapper._limit_support_changes(
        readonly_current, proposed_within, quadratic, linear, max_changes=2
    )
    assert within.dtype == np.dtype(int)
    assert within.flags.writeable
    assert within is not proposed_within
    assert np.array_equal(within, np.array([0, 1, 1, 1], dtype=int))

    proposed_many = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    # pylint: disable=protected-access
    capped = FeatureSelectionWrapper._limit_support_changes(
        readonly_current, proposed_many, quadratic, linear, max_changes=1
    )
    # Dropping index 0 has the most negative linear delta (-5.0).
    assert np.array_equal(capped, np.array([0, 1, 1, 1], dtype=int))

    # pylint: disable=protected-access
    unchanged = FeatureSelectionWrapper._limit_support_changes(
        readonly_current, proposed_many, quadratic, linear, max_changes=0
    )
    assert np.array_equal(unchanged, np.array([1, 1, 1, 1], dtype=int))


def test_validate_binary_mask_emits_no_warning_on_nan_or_inf() -> None:
    """Non-finite floating masks raise ValueError cleanly with zero RuntimeWarnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(
            ValueError, match="candidate_mask must contain only binary 0/1 values"
        ):
            _validate_binary_mask(np.array([0.0, np.nan, np.inf, -np.inf]), 4)

    assert not caught
