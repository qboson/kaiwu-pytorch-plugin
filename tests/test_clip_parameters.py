# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for clip_parameters validation, atomicity, and docstrings."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine


def _make_model(model_kind: str):
    if model_kind == "rbm":
        model = RestrictedBoltzmannMachine(3, 2, device=torch.device("cpu"))
        model.linear_bias.data = torch.tensor([-5.0, -0.5, 0.0, 0.5, 5.0])
        model.quadratic_coef.data = torch.tensor(
            [[-4.0, -1.0], [0.0, 1.0], [2.5, 6.0]]
        )
        return model
    model = BoltzmannMachine(4, device=torch.device("cpu"))
    model.linear_bias.data = torch.tensor([-5.0, -0.5, 0.5, 5.0])
    model.quadratic_coef.data = torch.tensor(
        [
            [-4.0, -1.0, 0.0, 1.0],
            [-1.0, 0.0, 2.5, 6.0],
            [0.0, 2.5, 0.0, -3.0],
            [1.0, 6.0, -3.0, 4.0],
        ]
    )
    return model


@pytest.mark.parametrize("model_kind", ["rbm", "bm"])
def test_clip_parameters_applies_h_to_linear_and_j_to_quadratic(
    model_kind: str,
) -> None:
    model = _make_model(model_kind)
    model.clip_parameters(h_range=(-0.25, 0.25), j_range=(-2.0, 2.0))

    assert model.linear_bias.min().item() >= -0.25
    assert model.linear_bias.max().item() <= 0.25
    assert torch.isclose(model.linear_bias.max(), torch.tensor(0.25))
    assert torch.isclose(model.linear_bias.min(), torch.tensor(-0.25))

    assert model.quadratic_coef.min().item() >= -2.0
    assert model.quadratic_coef.max().item() <= 2.0
    assert torch.isclose(model.quadratic_coef.max(), torch.tensor(2.0))
    assert torch.isclose(model.quadratic_coef.min(), torch.tensor(-2.0))


@pytest.mark.parametrize("model_kind", ["rbm", "bm"])
def test_clip_parameters_allows_degenerate_equal_bounds(model_kind: str) -> None:
    model = _make_model(model_kind)
    model.clip_parameters(h_range=(0.5, 0.5), j_range=(-0.75, -0.75))

    assert torch.all(model.linear_bias == 0.5)
    assert torch.all(model.quadratic_coef == -0.75)


@pytest.mark.parametrize("model_kind", ["rbm", "bm"])
def test_clip_parameters_accepts_numpy_scalars_and_inf(model_kind: str) -> None:
    model = _make_model(model_kind)
    orig_j = model.quadratic_coef.detach().clone()

    model.clip_parameters(
        h_range=(np.float32(-1.0), np.int64(1)),
        j_range=(-math.inf, math.inf),
    )

    assert model.linear_bias.min().item() == -1.0
    assert model.linear_bias.max().item() == 1.0
    assert torch.equal(model.quadratic_coef, orig_j)


@pytest.mark.parametrize("model_kind", ["rbm", "bm"])
@pytest.mark.parametrize(
    "bad_range",
    [
        (1.0, -1.0),
        (0.5, 0.49),
        (math.nan, 1.0),
        (-1.0, math.nan),
        (True, 2.0),
        (-1.0, False),
        (1.0,),
        (-1.0, 0.0, 1.0),
        "12",
        b"12",
        None,
        ("a", "b"),
        (1 + 2j, 3 + 4j),
    ],
    ids=[
        "inverted-symmetric",
        "inverted-narrow",
        "nan-low",
        "nan-high",
        "bool-low",
        "bool-high",
        "len-1",
        "len-3",
        "str",
        "bytes",
        "none",
        "non-numeric",
        "complex",
    ],
)
def test_clip_parameters_rejects_invalid_h_range_atomically(
    model_kind: str, bad_range
) -> None:
    model = _make_model(model_kind)
    orig_h = model.linear_bias.detach().clone()
    orig_j = model.quadratic_coef.detach().clone()

    with pytest.raises(ValueError, match="h_range"):
        model.clip_parameters(h_range=bad_range, j_range=(-1.0, 1.0))

    assert torch.equal(model.linear_bias, orig_h)
    assert torch.equal(model.quadratic_coef, orig_j)


@pytest.mark.parametrize("model_kind", ["rbm", "bm"])
@pytest.mark.parametrize(
    "bad_j_range",
    [(2.0, -2.0), (math.nan, 1.0), (False, True), (1.0,)],
    ids=["inverted", "nan", "bool", "wrong-len"],
)
def test_clip_parameters_validates_j_range_before_mutating_linear_bias(
    model_kind: str, bad_j_range
) -> None:
    """An invalid j_range must not leave linear_bias partially clipped."""
    model = _make_model(model_kind)
    orig_h = model.linear_bias.detach().clone()
    orig_j = model.quadratic_coef.detach().clone()

    with pytest.raises(ValueError, match="j_range"):
        model.clip_parameters(h_range=(-0.1, 0.1), j_range=bad_j_range)

    assert torch.equal(model.linear_bias, orig_h)
    assert torch.equal(model.quadratic_coef, orig_j)


@pytest.mark.parametrize("cls", [RestrictedBoltzmannMachine, BoltzmannMachine])
def test_clip_parameters_docstring_matches_ising_convention(cls) -> None:
    doc = cls.clip_parameters.__doc__ or ""
    h_idx = doc.index("h_range")
    j_idx = doc.index("j_range")
    h_desc = doc[h_idx:j_idx].lower()
    j_desc = doc[j_idx:].lower()

    assert "linear" in h_desc
    assert "quadratic" not in h_desc
    assert "quadratic" in j_desc
    assert "linear" not in j_desc.split("raises:")[0]
