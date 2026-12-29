# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for RBM and BM constructor argument validation (#213)."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine


class TestValidModelConstruction:
    """Ensure valid inputs retain exact existing behavior."""

    def test_rbm_accepts_int_numpy_int_and_numeric_string_sizes(self) -> None:
        for vis, hid in [
            (3, 2),
            (np.int64(3), np.int32(2)),
            ("3", "2"),
            (" 3 ", np.uint8(2)),
        ]:
            model = RestrictedBoltzmannMachine(vis, hid, device=torch.device("cpu"))
            assert isinstance(model.num_visible, int)
            assert isinstance(model.num_hidden, int)
            assert isinstance(model.num_nodes, int)
            assert (model.num_visible, model.num_hidden, model.num_nodes) == (3, 2, 5)
            assert model.quadratic_coef.shape == (3, 2)
            assert model.linear_bias.shape == (5,)
            out = model(torch.ones(2, 5))
            assert out.shape == (2,)

    def test_bm_accepts_int_numpy_int_and_numeric_string_sizes(self) -> None:
        for nodes in [4, np.int64(4), np.int32(4), "4", " 4 "]:
            model = BoltzmannMachine(nodes, device=torch.device("cpu"))
            assert isinstance(model.num_nodes, int)
            assert model.num_nodes == 4
            assert model.quadratic_coef.shape == (4, 4)
            assert model.linear_bias.shape == (4,)
            out = model(torch.ones(2, 4))
            assert out.shape == (2,)

    def test_rbm_preserves_explicit_valid_tensors(self) -> None:
        q = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        b = torch.arange(5, dtype=torch.float32)
        model = RestrictedBoltzmannMachine(
            3, 2, quadratic_coef=q, linear_bias=b, device=torch.device("cpu")
        )
        assert torch.equal(model.quadratic_coef.detach(), q)
        assert torch.equal(model.linear_bias.detach(), b)
        hid = model.get_hidden(torch.ones(2, 3))
        assert hid.shape == (2, 5)
        energy = model(hid)
        assert energy.shape == (2,)

    def test_bm_preserves_explicit_valid_tensors(self) -> None:
        q = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        b = torch.arange(4, dtype=torch.float32)
        model = BoltzmannMachine(
            4, quadratic_coef=q, linear_bias=b, device=torch.device("cpu")
        )
        assert torch.equal(model.quadratic_coef.detach(), q)
        assert torch.equal(model.linear_bias.detach(), b)
        energy = model(torch.ones(2, 4))
        assert energy.shape == (2,)

    def test_rbm_docstring_documents_linear_bias_shape(self) -> None:
        doc = RestrictedBoltzmannMachine.__doc__ or ""
        assert "[num_visible + num_hidden]" in doc
        assert "shape is [num_hidden]" not in doc


INVALID_SIZES = [
    0,
    -1,
    -10,
    np.int64(0),
    np.int64(-3),
    "0",
    "-2",
    2.5,
    3.0,
    np.float32(2.0),
    math.nan,
    math.inf,
    "2.5",
    "abc",
    "",
    "   ",
    True,
    False,
    np.bool_(True),
    None,
    [3],
    (3,),
]


class TestInvalidModelSizes:
    """Non-positive, float, bool, and non-numeric sizes fail fast with ValueError."""

    @pytest.mark.parametrize("bad_size", INVALID_SIZES)
    def test_rbm_rejects_invalid_num_visible(self, bad_size) -> None:
        with pytest.raises(ValueError, match="num_visible"):
            RestrictedBoltzmannMachine(bad_size, 2)

    @pytest.mark.parametrize("bad_size", INVALID_SIZES)
    def test_rbm_rejects_invalid_num_hidden(self, bad_size) -> None:
        with pytest.raises(ValueError, match="num_hidden"):
            RestrictedBoltzmannMachine(3, bad_size)

    @pytest.mark.parametrize("bad_size", INVALID_SIZES)
    def test_bm_rejects_invalid_num_nodes(self, bad_size) -> None:
        with pytest.raises(ValueError, match="num_nodes"):
            BoltzmannMachine(bad_size)


class TestInvalidParameterTensors:
    """Wrong shapes raise ValueError with expected shape; non-tensors raise TypeError."""

    @pytest.mark.parametrize(
        "bad_shape",
        [(4, 2), (3, 3), (2, 3), (6,), (3, 2, 1)],
    )
    def test_rbm_rejects_wrong_quadratic_coef_shape(self, bad_shape) -> None:
        with pytest.raises(ValueError, match=r"quadratic_coef.*\(3, 2\)"):
            RestrictedBoltzmannMachine(3, 2, quadratic_coef=torch.zeros(bad_shape))

    @pytest.mark.parametrize(
        "bad_shape",
        [(2,), (3,), (6,), (5, 1), (1, 5)],
    )
    def test_rbm_rejects_wrong_linear_bias_shape(self, bad_shape) -> None:
        with pytest.raises(ValueError, match=r"linear_bias.*\(5,\)"):
            RestrictedBoltzmannMachine(3, 2, linear_bias=torch.zeros(bad_shape))

    @pytest.mark.parametrize(
        "bad_shape",
        [(3, 3), (4, 3), (3, 4), (16,), (4, 4, 1)],
    )
    def test_bm_rejects_wrong_quadratic_coef_shape(self, bad_shape) -> None:
        with pytest.raises(ValueError, match=r"quadratic_coef.*\(4, 4\)"):
            BoltzmannMachine(4, quadratic_coef=torch.zeros(bad_shape))

    @pytest.mark.parametrize(
        "bad_shape",
        [(3,), (5,), (4, 1), (1, 4)],
    )
    def test_bm_rejects_wrong_linear_bias_shape(self, bad_shape) -> None:
        with pytest.raises(ValueError, match=r"linear_bias.*\(4,\)"):
            BoltzmannMachine(4, linear_bias=torch.zeros(bad_shape))

    @pytest.mark.parametrize(
        "bad_input",
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            np.zeros((3, 2), dtype=np.float32),
            "not-a-tensor",
        ],
    )
    def test_rbm_rejects_non_tensor_quadratic_coef_with_as_tensor_hint(
        self, bad_input
    ) -> None:
        with pytest.raises(TypeError, match=r"quadratic_coef.*torch\.as_tensor"):
            RestrictedBoltzmannMachine(3, 2, quadratic_coef=bad_input)

    @pytest.mark.parametrize(
        "bad_input",
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            np.zeros(5, dtype=np.float32),
        ],
    )
    def test_rbm_rejects_non_tensor_linear_bias_with_as_tensor_hint(
        self, bad_input
    ) -> None:
        with pytest.raises(TypeError, match=r"linear_bias.*torch\.as_tensor"):
            RestrictedBoltzmannMachine(3, 2, linear_bias=bad_input)

    @pytest.mark.parametrize(
        "bad_input",
        [
            [[0.0] * 4 for _ in range(4)],
            np.zeros((4, 4), dtype=np.float32),
        ],
    )
    def test_bm_rejects_non_tensor_quadratic_coef_with_as_tensor_hint(
        self, bad_input
    ) -> None:
        with pytest.raises(TypeError, match=r"quadratic_coef.*torch\.as_tensor"):
            BoltzmannMachine(4, quadratic_coef=bad_input)

    @pytest.mark.parametrize(
        "bad_input",
        [
            [0.0, 0.0, 0.0, 0.0],
            np.zeros(4, dtype=np.float32),
        ],
    )
    def test_bm_rejects_non_tensor_linear_bias_with_as_tensor_hint(
        self, bad_input
    ) -> None:
        with pytest.raises(TypeError, match=r"linear_bias.*torch\.as_tensor"):
            BoltzmannMachine(4, linear_bias=bad_input)
