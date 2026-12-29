# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for torch.Tensor and array-like inputs in UnsupervisedDBN."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from kaiwu.torch_plugin import UnsupervisedDBN


def _build_trained_dbn() -> UnsupervisedDBN:
    torch.manual_seed(42)
    dbn = UnsupervisedDBN(hidden_layers_structure=[4, 2])
    dbn.create_rbm_layer(input_dim=3)
    dbn.mark_as_trained()
    return dbn


def _sample_numpy_input() -> np.ndarray:
    return np.array(
        [
            [0.0, 1.0, 0.5],
            [1.0, 0.0, 1.0],
            [0.25, 0.75, 0.0],
            [1.0, 1.0, 0.25],
        ],
        dtype=np.float32,
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.bfloat16],
    ids=["float32", "float64", "bfloat16"],
)
def test_forward_and_transform_accept_floating_tensors(dtype: torch.dtype) -> None:
    dbn = _build_trained_dbn()
    arr = _sample_numpy_input()
    expected = dbn.forward(arr)

    tensor_in = torch.tensor(arr, dtype=dtype)
    expected_from_cast = dbn.forward(tensor_in.to(torch.float32).numpy())

    out_forward = dbn.forward(tensor_in)
    out_transform = dbn.transform(tensor_in)

    assert isinstance(out_forward, np.ndarray)
    assert out_forward.dtype == np.float32
    assert out_forward.shape == (4, 2)
    np.testing.assert_allclose(out_forward, expected_from_cast, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(out_forward, out_transform)
    if dtype in (torch.float32, torch.float64):
        np.testing.assert_allclose(out_forward, expected, rtol=1e-6, atol=1e-6)


def test_forward_and_reconstruct_accept_integer_tensors_and_python_lists() -> None:
    dbn = _build_trained_dbn()
    int_list = [[0, 1, 1], [1, 0, 0], [1, 1, 0]]
    arr = np.array(int_list, dtype=np.float32)
    int_tensor = torch.tensor(int_list, dtype=torch.int64)

    expected_fwd = dbn.forward(arr)
    expected_recon, expected_err = dbn.reconstruct(arr, layer_index=0)

    for candidate in (int_tensor, int_list):
        fwd = dbn.forward(candidate)
        recon, err = dbn.reconstruct(candidate, layer_index=0)
        assert isinstance(fwd, np.ndarray)
        assert isinstance(recon, np.ndarray)
        assert isinstance(err, np.ndarray)
        np.testing.assert_allclose(fwd, expected_fwd, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(recon, expected_recon, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(err, expected_err, rtol=1e-6, atol=1e-6)


def test_forward_and_reconstruct_accept_requires_grad_tensors_without_mutating() -> None:
    dbn = _build_trained_dbn()
    arr = _sample_numpy_input()
    expected_fwd = dbn.forward(arr)
    expected_recon, expected_err = dbn.reconstruct(arr, layer_index=0)

    grad_tensor = torch.tensor(arr, dtype=torch.float32, requires_grad=True)
    orig_snapshot = grad_tensor.detach().clone()

    fwd = dbn.forward(grad_tensor)
    recon, err = dbn.reconstruct(grad_tensor, layer_index=0)
    static_recon, static_err = UnsupervisedDBN.reconstruct_with_rbm(
        dbn.get_rbm_layer(0), grad_tensor
    )

    assert grad_tensor.requires_grad is True
    assert torch.equal(grad_tensor.detach(), orig_snapshot)
    np.testing.assert_allclose(fwd, expected_fwd, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(recon, expected_recon, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(err, expected_err, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(static_recon, expected_recon, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(static_err, expected_err, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.int64, torch.bfloat16],
    ids=["float32", "float64", "int64", "bfloat16"],
)
def test_reconstruct_with_rbm_matches_numpy_baseline(dtype: torch.dtype) -> None:
    dbn = _build_trained_dbn()
    rbm = dbn.get_rbm_layer(0)
    raw = np.array([[0, 1, 1], [1, 0, 1], [0, 0, 1]], dtype=np.float32)
    tensor_in = torch.tensor(raw, dtype=dtype)

    expected_recon, expected_err = UnsupervisedDBN.reconstruct_with_rbm(rbm, raw)
    recon, err = UnsupervisedDBN.reconstruct_with_rbm(rbm, tensor_in)

    assert isinstance(recon, np.ndarray)
    assert isinstance(err, np.ndarray)
    assert recon.shape == raw.shape
    assert err.shape == (raw.shape[0],)
    np.testing.assert_allclose(recon, expected_recon, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(err, expected_err, rtol=1e-6, atol=1e-6)


def test_tensor_input_preserves_unbuilt_and_untrained_guards() -> None:
    dbn = UnsupervisedDBN(hidden_layers_structure=[4, 2])
    tensor_in = torch.rand(2, 3)

    with pytest.raises(ValueError, match="Model not built yet"):
        dbn.forward(tensor_in)

    dbn.create_rbm_layer(input_dim=3)
    with pytest.raises(ValueError, match="Model not trained yet"):
        dbn.forward(tensor_in)
