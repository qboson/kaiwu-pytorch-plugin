# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for --lr validation in example/qdeq/simple/simple_train_example.py."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import pytest

_SIMPLE_DIR = Path(__file__).resolve().parents[1] / "example" / "qdeq" / "simple"
_SCRIPT_PATH = _SIMPLE_DIR / "simple_train_example.py"


def _load_train_example():
    """Load simple_train_example.py without leaving persistent sys.path mutations."""
    dir_str = str(_SIMPLE_DIR)
    inserted = dir_str not in sys.path
    if inserted:
        sys.path.insert(0, dir_str)
    try:
        spec = importlib.util.spec_from_file_location(
            "qdeq_simple_train_example_under_test", _SCRIPT_PATH
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if inserted and dir_str in sys.path:
            sys.path.remove(dir_str)


_TRAIN_MOD = _load_train_example()
parse_args = _TRAIN_MOD.parse_args
positive_finite_float = getattr(_TRAIN_MOD, "_positive_finite_float")


@pytest.mark.parametrize(
    "bad_lr",
    [
        "0",
        "-0",
        "0.0",
        "-0.0",
        "-0.1",
        "-1e-3",
        "nan",
        "NaN",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "Infinity",
        "1e-400",
        "1e400",
        "abc",
        "",
        "   ",
    ],
)
def test_parse_args_rejects_invalid_learning_rate_cli(
    bad_lr: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid --lr CLI inputs exit with argparse usage error (code 2)."""
    with pytest.raises(SystemExit) as exc_info:
        parse_args([f"--lr={bad_lr}"])
    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "learning rate must be a finite positive float" in stderr


@pytest.mark.parametrize("bad_lr", ["0", "-0.1", "nan", "inf"])
def test_parse_args_rejects_separate_token_invalid_lr(
    bad_lr: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Separate-token `--lr <value>` syntax rejects invalid values with usage error."""
    with pytest.raises(SystemExit) as exc_info:
        parse_args(["--lr", bad_lr])
    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "learning rate must be a finite positive float" in stderr


@pytest.mark.parametrize(
    "bad_direct",
    [True, False, None, object(), 0, -1.0, float("nan"), float("inf")],
)
def test_positive_finite_float_helper_rejects_direct_invalid_values(bad_direct) -> None:
    """Direct helper calls reject booleans, None, non-numeric, non-positive, and non-finite."""
    with pytest.raises(
        argparse.ArgumentTypeError,
        match="learning rate must be a finite positive float",
    ):
        positive_finite_float(bad_direct)


@pytest.mark.parametrize(
    ("raw_lr", "expected"),
    [
        ("1e-3", 1e-3),
        ("0.01", 0.01),
        ("1", 1.0),
        (" 2.5e-4 ", 2.5e-4),
    ],
)
def test_parse_args_accepts_positive_finite_learning_rates(
    raw_lr: str,
    expected: float,
) -> None:
    """Valid positive finite --lr strings parse to exact float values."""
    args = parse_args(["--lr", raw_lr])
    assert isinstance(args.lr, float)
    assert args.lr == pytest.approx(expected)


def test_parse_args_default_and_sys_argv_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-argument parse_args() preserves default lr=1e-3 and reads sys.argv."""
    monkeypatch.setattr(sys, "argv", ["simple_train_example.py"])
    default_args = parse_args()
    assert default_args.lr == pytest.approx(1e-3)

    monkeypatch.setattr(sys, "argv", ["simple_train_example.py", "--lr", "0.005"])
    custom_args = parse_args()
    assert custom_args.lr == pytest.approx(0.005)
