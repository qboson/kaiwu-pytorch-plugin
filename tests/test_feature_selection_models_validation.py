# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for feature-selection example model dimension validation."""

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
    / "feature_selection"
    / "feature_selection_models.py"
)


def _load_models_module():
    """Load example/feature_selection/feature_selection_models.py without mutating sys.path."""
    spec = importlib.util.spec_from_file_location(
        "feature_selection_models_under_test", _MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODELS = _load_models_module()
TinyCNN = _MODELS.TinyCNN
SimpleRNN = _MODELS.SimpleRNN
SimpleLSTM = _MODELS.SimpleLSTM


class _DimEnum(enum.IntEnum):
    """IntEnum helper verifying integral enum normalization."""

    FOUR = 4


@pytest.mark.parametrize(
    ("model_cls", "param_name"),
    [
        (TinyCNN, "image_size"),
        (SimpleRNN, "feature_dim"),
        (SimpleLSTM, "feature_dim"),
    ],
)
@pytest.mark.parametrize(
    "bad_value",
    [
        0,
        -1,
        -4,
        np.int64(0),
        np.int32(-2),
        True,
        False,
        np.bool_(True),
        2.0,
        2.5,
        float("nan"),
        float("inf"),
        "4",
        None,
        torch.tensor(4),
        type("_IndexOnly", (), {"__index__": lambda self: 4})(),
    ],
)
def test_models_reject_invalid_dimensions_with_value_error(
    model_cls,
    param_name: str,
    bad_value,
) -> None:
    """All three example models reject non-positive, boolean, and non-integral dims."""
    with pytest.raises(ValueError, match=f"{param_name} must be a positive integer"):
        model_cls(bad_value)


@pytest.mark.parametrize("dim_value", [4, np.int64(4), np.int32(4), _DimEnum.FOUR])
def test_tiny_cnn_accepts_positive_integral_image_size(dim_value) -> None:
    """TinyCNN normalizes positive integral image_size to native int and runs forward."""
    model = TinyCNN(dim_value)
    assert isinstance(model.image_size, int) and not isinstance(model.image_size, bool)
    assert model.image_size == 4
    logits = model(torch.zeros((3, 16), dtype=torch.float32))
    assert logits.shape == (3, 2)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("model_cls", [SimpleRNN, SimpleLSTM])
@pytest.mark.parametrize("dim_value", [4, np.int64(4), np.int32(4), _DimEnum.FOUR])
def test_recurrent_models_accept_positive_integral_feature_dim(
    model_cls, dim_value
) -> None:
    """SimpleRNN and SimpleLSTM normalize positive integral feature_dim and run forward."""
    model = model_cls(dim_value)
    assert isinstance(model.feature_dim, int) and not isinstance(
        model.feature_dim, bool
    )
    assert model.feature_dim == 4
    logits = model(torch.zeros((3, 5, 4), dtype=torch.float32))
    assert logits.shape == (3, 2)
    assert torch.isfinite(logits).all()
