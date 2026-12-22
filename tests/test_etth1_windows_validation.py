# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for ETTh1Windows parameter validation in QDEQ example."""

from __future__ import annotations

import enum
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qdeq"
    / "simple"
    / "etth1_common.py"
)


def _load_etth1_common():
    """Load example/qdeq/simple/etth1_common.py without mutating sys.path."""
    spec = importlib.util.spec_from_file_location("etth1_common_under_test", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ETTH1 = _load_etth1_common()
ETTh1Windows = _ETTH1.ETTh1Windows


class _IntStep(enum.IntEnum):
    """IntEnum helper verifying integral enum compatibility."""

    TWO = 2


@pytest.mark.parametrize("bad_value", [0, -1, -5, np.int64(0), np.int32(-2)])
def test_etth1_windows_rejects_non_positive_seq_len(bad_value) -> None:
    """Zero or negative seq_len raises ValueError naming seq_len."""
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    with pytest.raises(
        ValueError, match=f"seq_len must be a positive integer, got {int(bad_value)}."
    ):
        ETTh1Windows(values, seq_len=bad_value, pred_len=2, stride=1)


@pytest.mark.parametrize("bad_value", [0, -1, -4, np.int64(0), np.int32(-3)])
def test_etth1_windows_rejects_non_positive_pred_len(bad_value) -> None:
    """Zero or negative pred_len raises ValueError naming pred_len."""
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    with pytest.raises(
        ValueError, match=f"pred_len must be a positive integer, got {int(bad_value)}."
    ):
        ETTh1Windows(values, seq_len=3, pred_len=bad_value, stride=1)


@pytest.mark.parametrize("bad_value", [0, -1, -2, np.int64(0), np.int32(-4)])
def test_etth1_windows_rejects_non_positive_stride(bad_value) -> None:
    """Zero or negative stride raises ValueError naming stride."""
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    with pytest.raises(
        ValueError, match=f"stride must be a positive integer, got {int(bad_value)}."
    ):
        ETTh1Windows(values, seq_len=3, pred_len=2, stride=bad_value)


@pytest.mark.parametrize("param_name", ["seq_len", "pred_len", "stride"])
@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        np.bool_(True),
        1.0,
        1.5,
        float("nan"),
        float("inf"),
        "2",
        None,
        torch.tensor(2),
    ],
)
def test_etth1_windows_rejects_non_integer_and_bool_params(
    param_name: str,
    bad_value,
) -> None:
    """Booleans, floats, strings, None, and tensors raise TypeError naming the parameter."""
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    kwargs = {"seq_len": 3, "pred_len": 2, "stride": 1}
    kwargs[param_name] = bad_value
    with pytest.raises(
        TypeError,
        match=f"{param_name} must be a positive integer, got {type(bad_value).__name__}.",
    ):
        ETTh1Windows(values, **kwargs)


def test_etth1_windows_accepts_positive_ints_numpy_ints_and_int_enum() -> None:
    """Valid positive integer types normalize to native int and produce exact windows."""
    values = np.arange(20, dtype=np.float32).reshape(10, 2)

    ds_native = ETTh1Windows(values, seq_len=3, pred_len=2, stride=2)
    ds_numpy = ETTh1Windows(
        values, seq_len=np.int64(3), pred_len=np.int32(2), stride=_IntStep.TWO
    )

    assert isinstance(ds_numpy.seq_len, int) and not isinstance(ds_numpy.seq_len, bool)
    assert isinstance(ds_numpy.pred_len, int) and not isinstance(ds_numpy.pred_len, bool)
    assert ds_native.starts == [0, 2, 4]
    assert ds_numpy.starts == ds_native.starts
    assert len(ds_native) == 3

    for idx, start in enumerate(ds_native.starts):
        hist, fut = ds_native[idx]
        hist_np, fut_np = ds_numpy[idx]
        assert hist.shape == (3, 2)
        assert fut.shape == (2, 2)
        assert torch.equal(hist, hist_np)
        assert torch.equal(fut, fut_np)
        assert torch.equal(hist, torch.as_tensor(values[start : start + 3]))
        assert torch.equal(fut, torch.as_tensor(values[start + 3 : start + 5]))


def test_etth1_windows_accepts_tensor_input_and_preserves_short_split_behavior() -> None:
    """Torch tensor inputs and shorter-than-window splits preserve existing semantics."""
    tensor_values = torch.arange(16, dtype=torch.float64).reshape(8, 2)
    ds_valid = ETTh1Windows(tensor_values, seq_len=4, pred_len=4, stride=1)
    assert len(ds_valid) == 1
    hist, fut = ds_valid[0]
    assert hist.dtype == torch.float32
    assert hist.shape == (4, 2)
    assert fut.shape == (4, 2)

    ds_short = ETTh1Windows(tensor_values, seq_len=5, pred_len=4, stride=1)
    assert len(ds_short) == 0
    assert not ds_short.starts
