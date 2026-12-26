# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for AIFS QUBO solver input and finiteness validation."""

from __future__ import annotations

import numpy as np
import pytest

from kaiwu.torch_plugin.optimization.qubo import (
    _solve_ising_local_search,
    _solve_ising_sa,
    solve_qubo,
)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_local_search_rejects_non_finite_ising_matrix(bad_value) -> None:
    """_solve_ising_local_search must reject NaN and Inf Ising entries."""
    mat = np.array([[0.0, bad_value, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        _solve_ising_local_search(mat, initial_binary=np.array([0, 1]))


@pytest.mark.parametrize("bad_max_iter", [0, -1, True, False, 1.5])
def test_local_search_rejects_invalid_max_iter(bad_max_iter) -> None:
    """Booleans, fractional floats, and non-positive max_iter must raise."""
    mat = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="max_iter"):
        _solve_ising_local_search(mat, max_iter=bad_max_iter)


@pytest.mark.parametrize(
    "bad_binary",
    [
        np.array([0.5, 0.5]),
        np.array([1.9, 0.0]),
        np.array([True, False]),
        np.array([np.nan, 0.0]),
        np.array([np.inf, 1.0]),
        np.array([0, 2]),
    ],
)
def test_solve_qubo_rejects_fractional_boolean_or_non_binary_initial_state(
    bad_binary,
) -> None:
    """solve_qubo must not silently truncate non-integer or boolean initial states."""
    q = np.eye(2)
    l = np.zeros(2)
    with pytest.raises(ValueError, match="initial_state"):
        solve_qubo(q, l, bad_binary, solver="local_search")


@pytest.mark.parametrize(
    "bad_binary",
    [np.array([0.5, 1.0]), np.array([True, False]), np.array([1.2, 0.0])],
)
def test_solver_helpers_reject_truncated_initial_binary(bad_binary) -> None:
    """Direct local_search and sa helpers reject fractional/boolean initial_binary."""
    mat = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="initial_binary"):
        _solve_ising_local_search(mat, initial_binary=bad_binary)
    with pytest.raises(ValueError, match="initial_binary"):
        _solve_ising_sa(mat, initial_binary=bad_binary)


def test_solve_qubo_accepts_exact_int_and_float_binary_states() -> None:
    """Exact {0, 1} integer and {0.0, 1.0} float initial states remain accepted."""
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    l = np.array([-2.0, 2.0])
    res_int = solve_qubo(q, l, np.array([0, 1]), solver="local_search")
    res_flt = solve_qubo(q, l, np.array([0.0, 1.0]), solver="local_search")
    np.testing.assert_array_equal(res_int, np.array([1, 0]))
    np.testing.assert_array_equal(res_flt, np.array([1, 0]))
