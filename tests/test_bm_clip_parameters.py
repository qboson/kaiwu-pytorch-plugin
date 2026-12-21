# -*- coding: utf-8 -*-
"""Regression tests for BoltzmannMachine and RestrictedBoltzmannMachine clip_parameters."""

from collections.abc import Mapping
from decimal import Decimal
from fractions import Fraction
from itertools import count
import math
import numbers
import warnings

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm._clip_ranges import validate_clip_range


class _FalsyRange:
    """Custom sequence whose truthiness is False."""

    def __init__(self, values):
        self._values = tuple(values)

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(self._values)


class _GetItemOnlyRange:
    """Old-style sequence supporting indexing without __iter__."""

    def __init__(self, values):
        self._values = tuple(values)

    def __getitem__(self, index):
        return self._values[index]

    def __len__(self):
        return len(self._values)


class _BrokenIterable:
    """Object whose __iter__ raises TypeError."""

    def __iter__(self):
        raise TypeError("broken iterator")

    def __len__(self):
        return 2


class _DummyMapping(Mapping):
    """Custom Mapping implementation that should be rejected as a clip range."""

    def __init__(self, data):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class _BrokenReal(numbers.Real):
    """Custom numbers.Real whose __float__ fails."""

    def __float__(self):
        raise ValueError("cannot convert to float")

    def __abs__(self):
        return self

    def __add__(self, other):
        return NotImplemented

    def __ceil__(self):
        return 0

    def __eq__(self, other):
        return False

    def __floor__(self):
        return 0

    def __floordiv__(self, other):
        return NotImplemented

    def __le__(self, other):
        return False

    def __lt__(self, other):
        return False

    def __mod__(self, other):
        return NotImplemented

    def __mul__(self, other):
        return NotImplemented

    def __neg__(self):
        return self

    def __pos__(self):
        return self

    def __pow__(self, exponent):
        return NotImplemented

    def __radd__(self, other):
        return NotImplemented

    def __rfloordiv__(self, other):
        return NotImplemented

    def __rmod__(self, other):
        return NotImplemented

    def __rmul__(self, other):
        return NotImplemented

    def __round__(self, ndigits=None):
        return 0

    def __rpow__(self, base):
        return NotImplemented

    def __rtruediv__(self, other):
        return NotImplemented

    def __truediv__(self, other):
        return NotImplemented

    def __trunc__(self):
        return 0


class _IncomparableReal(_BrokenReal):
    """Custom numbers.Real whose __float__ succeeds but ordering fails."""

    def __init__(self, value: float):
        self._value = value

    def __float__(self):
        return self._value

    def __le__(self, other):
        return NotImplemented

    def __lt__(self, other):
        return NotImplemented

    def __gt__(self, other):
        return NotImplemented


def _make_model(model_kind: str, dtype: torch.dtype = torch.float32):
    """Construct a BM or RBM with known out-of-range weights on CPU."""
    if model_kind == "bm":
        linear = torch.tensor([-5.0, -0.5, 0.5, 5.0], dtype=dtype)
        quad = torch.tensor(
            [
                [-4.0, -2.0, 0.0, 2.0],
                [-2.0, -1.0, 1.0, 4.0],
                [0.0, 1.0, 3.0, -3.0],
                [2.0, 4.0, -3.0, 6.0],
            ],
            dtype=dtype,
        )
        return BoltzmannMachine(
            4,
            quadratic_coef=quad,
            linear_bias=linear,
            device=torch.device("cpu"),
        )
    linear = torch.tensor([-5.0, -0.5, 0.5, 5.0], dtype=dtype)
    quad = torch.tensor([[-4.0, 4.0], [-0.25, 2.5]], dtype=dtype)
    return RestrictedBoltzmannMachine(
        2,
        2,
        quadratic_coef=quad,
        linear_bias=linear,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize("model_kind", ["bm", "rbm"])
def test_clip_parameters_valid_two_bounds_and_one_bound(model_kind):
    """Both two-bound and lower-only one-bound ranges clamp the right parameters."""
    model = _make_model(model_kind)
    # Non-overlapping h_range and j_range lock parameter-to-range mapping.
    assert model.clip_parameters((-0.25, 0.25), (-2.0, 2.0)) is None
    assert model.linear_bias.requires_grad is True
    assert model.quadratic_coef.requires_grad is True
    assert torch.equal(
        model.linear_bias.detach(),
        torch.tensor([-0.25, -0.25, 0.25, 0.25], dtype=torch.float32),
    )
    expected_quad = (
        torch.tensor(
            [
                [-2.0, -2.0, 0.0, 2.0],
                [-2.0, -1.0, 1.0, 2.0],
                [0.0, 1.0, 2.0, -2.0],
                [2.0, 2.0, -2.0, 2.0],
            ],
            dtype=torch.float32,
        )
        if model_kind == "bm"
        else torch.tensor([[-2.0, 2.0], [-0.25, 2.0]], dtype=torch.float32)
    )
    assert torch.equal(model.quadratic_coef.detach(), expected_quad)

    # Single-bound range clamps minimum only while preserving upper values.
    model_one = _make_model(model_kind)
    assert model_one.clip_parameters((-1.0,), (-0.5,)) is None
    assert torch.equal(
        model_one.linear_bias.detach(),
        torch.tensor([-1.0, -0.5, 0.5, 5.0], dtype=torch.float32),
    )
    expected_quad_one = (
        torch.tensor(
            [
                [-0.5, -0.5, 0.0, 2.0],
                [-0.5, -0.5, 1.0, 4.0],
                [0.0, 1.0, 3.0, -0.5],
                [2.0, 4.0, -0.5, 6.0],
            ],
            dtype=torch.float32,
        )
        if model_kind == "bm"
        else torch.tensor([[-0.5, 4.0], [-0.25, 2.5]], dtype=torch.float32)
    )
    assert torch.equal(model_one.quadratic_coef.detach(), expected_quad_one)

    # Equal bounds clamp every weight to the single constant value.
    model_eq = _make_model(model_kind)
    assert model_eq.clip_parameters((0.25, 0.25), (-0.75, -0.75)) is None
    assert torch.all(model_eq.linear_bias.detach() == 0.25)
    assert torch.all(model_eq.quadratic_coef.detach() == -0.75)


@pytest.mark.parametrize("model_kind", ["bm", "rbm"])
def test_clip_parameters_accepts_diverse_valid_containers_and_numeric_types(model_kind):
    """Supported containers and exact numeric types work with zero RuntimeWarnings."""
    readonly_arr = np.array([-1.0, 1.0], dtype=np.float32)
    readonly_arr.setflags(write=False)
    obj_tensor_arr = np.empty(2, dtype=object)
    obj_tensor_arr[0] = torch.tensor(-1.0, requires_grad=True)
    obj_tensor_arr[1] = torch.tensor(1.0, dtype=torch.bfloat16)

    valid_ranges = [
        [-1.0, 1.0],
        (-1, 1),
        (0.0, -0.0),
        (-0.0, 0.0),
        (Fraction(-1, 2), Fraction(1, 2)),
        (np.float16(-0.5), np.float16(0.5)),
        (np.int64(-2), np.uint64(2**63)),
        (-2**100, 2**100),
        (x for x in (-1.0, 1.0)),
        (x for x in (-1.0,)),
        _FalsyRange((-1.0, 1.0)),
        _GetItemOnlyRange((-1.0, 1.0)),
        readonly_arr,
        np.ma.array([-1.0, 1.0], mask=False),
        obj_tensor_arr,
        torch.tensor([-1.0, 1.0], dtype=torch.bfloat16, requires_grad=True),
        torch.tensor([-1.0]),
        (torch.tensor(-1.0, requires_grad=True), torch.tensor(1.0, dtype=torch.bfloat16)),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for clip_range in valid_ranges:
            model = _make_model(model_kind)
            model.clip_parameters(clip_range, (-1.0, 1.0))
            assert torch.all(torch.isfinite(model.linear_bias))
            assert torch.all(torch.isfinite(model.quadratic_coef))

    assert caught == []


@pytest.mark.parametrize("model_kind", ["bm", "rbm"])
@pytest.mark.parametrize(
    ("bad_range", "expected_pattern"),
    [
        # Reversed order (standard and precision-loss traps)
        ((1.0, -1.0), r"min <= max"),
        ([0.5, -0.5], r"min <= max"),
        ((Fraction(10**400 + 1, 10**400), Fraction(1, 1)), r"min <= max"),
        ((Fraction(0, 1), Fraction(-1, 10**400)), r"min <= max"),
        ((2**53 + 1, 2**53), r"min <= max"),
        (torch.tensor([2**53 + 1, 2**53], dtype=torch.int64), r"min <= max"),
        # NaN and +/-Inf
        ((float("nan"), 1.0), r"finite real numbers"),
        ((-1.0, float("nan")), r"finite real numbers"),
        ((float("nan"),), r"finite real numbers"),
        ((float("-inf"), 1.0), r"finite real numbers"),
        ((-1.0, float("inf")), r"finite real numbers"),
        ((float("inf"),), r"finite real numbers"),
        ((np.nan, 1.0), r"finite real numbers"),
        ((-np.inf, np.inf), r"finite real numbers"),
        ((torch.tensor(float("nan")), 1.0), r"finite real numbers"),
        ((torch.tensor(float("inf")),), r"finite real numbers"),
        # Wrong length (0, 3+, infinite iterator)
        ((), r"1 or 2 bounds"),
        ([], r"1 or 2 bounds"),
        ((-1.0, 0.0, 1.0), r"1 or 2 bounds"),
        (count(), r"1 or 2 bounds"),
        (torch.tensor([]), r"1 or 2 bounds"),
        (torch.tensor([-1.0, 0.0, 1.0]), r"1 or 2 bounds"),
        (np.array([]), r"1 or 2 bounds"),
        (np.array([-1.0, 0.0, 1.0]), r"1 or 2 bounds"),
        # Non-iterable, wrong container types, and wrong tensor/ndarray dimensions
        (None, r"iterable of 1 or 2"),
        (1.0, r"iterable of 1 or 2"),
        (True, r"iterable of 1 or 2"),
        ("1", r"iterable of 1 or 2"),
        ("-1", r"iterable of 1 or 2"),
        (b"12", r"iterable of 1 or 2"),
        (bytearray(b"12"), r"iterable of 1 or 2"),
        (memoryview(b"12"), r"iterable of 1 or 2"),
        (memoryview(b"1"), r"iterable of 1 or 2"),
        (memoryview(b"1234")[:2], r"iterable of 1 or 2"),
        (memoryview(b"\x01\x02"), r"iterable of 1 or 2"),
        ({0: -1.0, 1: 1.0}, r"iterable of 1 or 2"),
        ({0: -1.0, 1: 1.0}.values(), r"iterable of 1 or 2"),
        (_DummyMapping({0: -1.0, 1: 1.0}), r"iterable of 1 or 2"),
        ({-1.0, 1.0}, r"iterable of 1 or 2"),
        (frozenset([-1.0, 1.0]), r"iterable of 1 or 2"),
        (_BrokenIterable(), r"iterable of 1 or 2"),
        (torch.tensor(1.0), r"1-D sequence"),
        (torch.tensor([[-1.0, 1.0]]), r"1-D sequence"),
        (np.array(1.0), r"1-D sequence"),
        (np.array([[-1.0, 1.0]]), r"1-D sequence"),
        # Bool, None, complex, Decimal, strings, non-scalar elements, masked, overflow
        ((True, 1.0), r"finite real numbers"),
        ((-1.0, False), r"finite real numbers"),
        ((np.bool_(False), 1.0), r"finite real numbers"),
        ((torch.tensor(True), 1.0), r"finite real numbers"),
        (torch.tensor([True, False]), r"finite real numbers"),
        (torch.tensor([1.0 + 0.0j, 2.0 + 0.0j]), r"finite real numbers"),
        (
            torch.sparse_coo_tensor(
                [[0, 1]], [-1.0, 1.0], (2,), check_invariants=True
            ),
            r"finite real numbers",
        ),
        (torch.empty(2, device="meta"), r"finite real numbers"),
        ((torch.empty((), device="meta"), 1.0), r"finite real numbers"),
        (np.array([True, False]), r"finite real numbers"),
        (np.array([1.0 + 0.0j, 2.0 + 0.0j]), r"finite real numbers"),
        ((None, 1.0), r"finite real numbers"),
        ((-1.0, None), r"finite real numbers"),
        ((None,), r"finite real numbers"),
        ((1.0 + 0.0j, 2.0), r"finite real numbers"),
        ((torch.tensor(1.0 + 0.0j), 2.0), r"finite real numbers"),
        ((Decimal("-1.0"), Decimal("1.0")), r"finite real numbers"),
        (("-1.0", "1.0"), r"finite real numbers"),
        ((torch.tensor([-1.0]), torch.tensor([1.0])), r"finite real numbers"),
        ((np.array(-1.0), np.array(1.0)), r"finite real numbers"),
        (np.ma.array([-1.0, 1.0], mask=[False, True]), r"finite real numbers"),
        (np.ma.array([-1.0, 1.0], mask=True), r"finite real numbers"),
        ([1.0, np.ma.masked], r"finite real numbers"),
        ((10**400, 10**400 + 1), r"finite real numbers"),
        ((Fraction(10**400, 1),), r"finite real numbers"),
        ((_BrokenReal(),), r"finite real numbers"),
        ((_IncomparableReal(-1.0), _IncomparableReal(1.0)), r"finite real numbers"),
        ((_IncomparableReal(0.5),), r"finite real numbers"),
    ],
)
def test_clip_parameters_rejects_invalid_ranges_atomically(
    model_kind, bad_range, expected_pattern
):
    """Invalid h_range or j_range raises ValueError without mutating either weight."""
    # Invalid h_range with valid j_range
    model_h = _make_model(model_kind)
    h_before = model_h.linear_bias.detach().clone()
    j_before = model_h.quadratic_coef.detach().clone()
    with pytest.raises(ValueError, match=f"h_range.*{expected_pattern}"):
        model_h.clip_parameters(bad_range, (-1.0, 1.0))
    assert torch.equal(model_h.linear_bias.detach(), h_before)
    assert torch.equal(model_h.quadratic_coef.detach(), j_before)

    # Valid h_range with invalid j_range must NOT mutate linear_bias (atomicity!)
    model_j = _make_model(model_kind)
    h_before_j = model_j.linear_bias.detach().clone()
    j_before_j = model_j.quadratic_coef.detach().clone()
    with pytest.raises(ValueError, match=f"j_range.*{expected_pattern}"):
        model_j.clip_parameters((-1.0, 1.0), bad_range)
    assert torch.equal(model_j.linear_bias.detach(), h_before_j)
    assert torch.equal(model_j.quadratic_coef.detach(), j_before_j)


@pytest.mark.parametrize("model_kind", ["bm", "rbm"])
def test_clip_parameters_dtype_finite_range_guard_and_atomicity(model_kind):
    """Bounds outside target floating dtype range fail atomically with ValueError."""
    # float32 rejects bounds > float32.max (~3.4e38) before mutating either weight
    model_f32 = _make_model(model_kind, dtype=torch.float32)
    h_before = model_f32.linear_bias.detach().clone()
    j_before = model_f32.quadratic_coef.detach().clone()
    with pytest.raises(ValueError, match=r"j_range bounds must be within the finite range"):
        model_f32.clip_parameters((-1.0, 1.0), (-1e40, 1e40))
    assert torch.equal(model_f32.linear_bias.detach(), h_before)
    assert torch.equal(model_f32.quadratic_coef.detach(), j_before)

    # float64 accepts (-1e40, 1e40) cleanly and rejects > float64.max exact int
    model_f64 = _make_model(model_kind, dtype=torch.float64)
    model_f64.clip_parameters((-1e40, 1e40), (-1e40, 1e40))
    assert torch.all(torch.isfinite(model_f64.linear_bias))
    assert torch.all(torch.isfinite(model_f64.quadratic_coef))
    h64_before = model_f64.linear_bias.detach().clone()
    j64_before = model_f64.quadratic_coef.detach().clone()
    with pytest.raises(ValueError, match=r"j_range bounds must be within the finite range"):
        model_f64.clip_parameters((-1.0, 1.0), (-1.0, 2**1024 - 2**971 + 1))
    assert torch.equal(model_f64.linear_bias.detach(), h64_before)
    assert torch.equal(model_f64.quadratic_coef.detach(), j64_before)

    # float16 rejects values above 65504 (including ultra-close Fraction) atomically
    model_f16 = _make_model(model_kind, dtype=torch.float16)
    h16_before = model_f16.linear_bias.detach().clone()
    j16_before = model_f16.quadratic_coef.detach().clone()
    with pytest.raises(ValueError, match=r"j_range bounds must be within the finite range"):
        model_f16.clip_parameters(
            (-1.0, 1.0),
            (Fraction(-1, 1), Fraction(65504 * 10**400 + 1, 10**400)),
        )
    assert torch.equal(model_f16.linear_bias.detach(), h16_before)
    assert torch.equal(model_f16.quadratic_coef.detach(), j16_before)

    # bfloat16 works cleanly up to exact finfo bounds and rejects nextafter above max
    model_bf16 = _make_model(model_kind, dtype=torch.bfloat16)
    bf16_info = torch.finfo(torch.bfloat16)
    model_bf16.clip_parameters((bf16_info.min, bf16_info.max), (-2.0, 2.0))
    model_bf16.clip_parameters((-1.0, 1.0), (-2.0, 2.0))
    assert torch.all(model_bf16.linear_bias.detach() <= 1.0)
    assert torch.all(model_bf16.linear_bias.detach() >= -1.0)
    hbf_before = model_bf16.linear_bias.detach().clone()
    jbf_before = model_bf16.quadratic_coef.detach().clone()
    with pytest.raises(ValueError, match=r"h_range bounds must be within the finite range"):
        model_bf16.clip_parameters(
            (-1.0, math.nextafter(bf16_info.max, math.inf)),
            (-1.0, 1.0),
        )
    assert torch.equal(model_bf16.linear_bias.detach(), hbf_before)
    assert torch.equal(model_bf16.quadratic_coef.detach(), jbf_before)


def test_validate_clip_range_helper_dtype_branches():
    """Direct helper checks cover dtype=None and non-floating dtype branches."""
    assert validate_clip_range((-1, 2), "h_range") == (-1.0, 2.0)
    assert validate_clip_range((-1.5,), "h_range", dtype=torch.int64) == (-1.5,)
    assert validate_clip_range(
        (torch.finfo(torch.float32).min, torch.finfo(torch.float32).max),
        "j_range",
        dtype=torch.float32,
    ) == (torch.finfo(torch.float32).min, torch.finfo(torch.float32).max)


@pytest.mark.parametrize("model_kind", ["bm", "rbm"])
def test_clip_parameters_does_not_mutate_caller_inputs(model_kind):
    """Caller-supplied list, ndarray, and tensor ranges remain unmodified."""
    model = _make_model(model_kind)
    h_list = [-1.0, 1.0]
    j_arr = np.array([-2.0, 2.0], dtype=np.float32)
    h_tensor = torch.tensor([-0.5, 0.5], dtype=torch.float32)

    model.clip_parameters(h_list, j_arr)
    assert h_list == [-1.0, 1.0]
    assert np.array_equal(j_arr, np.array([-2.0, 2.0], dtype=np.float32))

    model.clip_parameters(h_tensor, (-1.0, 1.0))
    assert torch.equal(h_tensor, torch.tensor([-0.5, 0.5], dtype=torch.float32))
