# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for AbstractBoltzmannMachine.objective state validation."""

import warnings

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm.abstract_boltzmann_machine import AbstractBoltzmannMachine
from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def _make_model(kind: str, dtype: torch.dtype = torch.float32) -> AbstractBoltzmannMachine:
    """Create a deterministic 4-node Boltzmann machine on CPU."""
    torch.manual_seed(0)
    if kind == "bm":
        model = BoltzmannMachine(num_nodes=4, device="cpu")
    elif kind == "rbm":
        model = RestrictedBoltzmannMachine(num_visible=2, num_hidden=2, device="cpu")
    elif kind == "gbrbm_vis":
        model = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=2, num_hidden=2, is_visible_gaussian=True, dtype=dtype, device="cpu"
        )
    elif kind == "gbrbm_hid":
        model = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=2, num_hidden=2, is_visible_gaussian=False, dtype=dtype, device="cpu"
        )
    else:  # pragma: no cover - defensive test helper guard
        raise ValueError(f"Unknown model kind: {kind}")
    return model.to(dtype=dtype)


def _make_special_invalid_tensor(kind: str) -> torch.Tensor:
    """Construct special layout/quantized tensors without leaking prototype warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        builders = {
            "sparse_coo": lambda: torch.sparse_coo_tensor(
                torch.tensor([[0, 1], [0, 3]], dtype=torch.long),
                torch.tensor([1.0, 1.0], dtype=torch.float32),
                size=(2, 4),
                check_invariants=True,
            ),
            "sparse_csr": lambda: torch.zeros(2, 4, dtype=torch.float32).to_sparse_csr(),
            "sparse_csc": lambda: torch.zeros(2, 4, dtype=torch.float32).to_sparse_csc(),
            "nested_strided_ragged": lambda: torch.nested.nested_tensor(
                [[0.0, 1.0], [1.0, 0.0, 1.0]]
            ),
            "nested_strided_rect": lambda: torch.nested.nested_tensor(
                [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]]
            ),
            "nested_jagged": lambda: torch.nested.nested_tensor(
                [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]],
                layout=torch.jagged,
            ),
            "quantized_quint8": lambda: torch.quantize_per_tensor(
                torch.zeros(2, 4, dtype=torch.float32),
                scale=0.1,
                zero_point=0,
                dtype=torch.quint8,
            ),
        }
        return builders[kind]()


class _CountingBM(BoltzmannMachine):
    """BoltzmannMachine subclass that counts forward invocations."""

    def __init__(self, num_nodes: int) -> None:
        super().__init__(num_nodes=num_nodes, device="cpu")
        self.forward_calls = 0

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return super().forward(s_all)


class _VisibleHiddenOnlyBM(AbstractBoltzmannMachine):
    """Custom subclass exposing num_visible and num_hidden instead of num_nodes."""

    def __init__(self, num_visible: int, num_hidden: int) -> None:
        super().__init__(device="cpu")
        self.num_visible = num_visible
        self.num_hidden = num_hidden

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        return s_all.sum(dim=-1)

    def _to_ising_matrix(self):
        raise NotImplementedError


class _MinimalCustomBM(AbstractBoltzmannMachine):
    """Minimal custom subclass without node-count attributes."""

    def __init__(self, num_nodes=None) -> None:
        super().__init__(device="cpu")
        if num_nodes is not None:
            self.num_nodes = num_nodes

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        return s_all.to(torch.float32).sum(dim=-1)

    def _to_ising_matrix(self):
        raise NotImplementedError


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize("arg_name", ["s_positive", "s_negative"])
@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        [[0.0, 1.0, 0.0, 1.0]],
        ((0.0, 1.0, 0.0, 1.0),),
        np.zeros((2, 4), dtype=np.float32),
        1,
        1.5,
        "states",
    ],
)
def test_objective_rejects_non_tensor_inputs(model_kind, arg_name, bad_input):
    """Non-tensor arguments must raise TypeError naming the offending parameter."""
    model = _make_model(model_kind)
    valid = torch.zeros(2, 4)
    kwargs = {"s_positive": valid, "s_negative": valid}
    kwargs[arg_name] = bad_input

    with pytest.raises(TypeError, match=arg_name):
        model.objective(**kwargs)


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize("arg_name", ["s_positive", "s_negative"])
@pytest.mark.parametrize(
    "tensor_kind",
    [
        "sparse_coo",
        "sparse_csr",
        "sparse_csc",
        "nested_strided_ragged",
        "nested_strided_rect",
        "nested_jagged",
        "quantized_quint8",
    ],
)
def test_objective_rejects_non_dense_or_quantized_tensors(
    model_kind, arg_name, tensor_kind
):
    """Sparse, nested, and quantized tensors must raise ValueError before shape reads."""
    model = _make_model(model_kind)
    valid = torch.zeros(2, 4)
    kwargs = {"s_positive": valid, "s_negative": valid}
    kwargs[arg_name] = _make_special_invalid_tensor(tensor_kind)

    with pytest.raises(ValueError, match=arg_name):
        model.objective(**kwargs)


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize("arg_name", ["s_positive", "s_negative"])
@pytest.mark.parametrize("bad_dtype", [torch.bool, torch.complex64, torch.complex128])
def test_objective_rejects_bool_and_complex_tensors(model_kind, arg_name, bad_dtype):
    """Boolean and complex tensors must raise ValueError naming the parameter."""
    model = _make_model(model_kind)
    valid = torch.zeros(2, 4)
    kwargs = {"s_positive": valid, "s_negative": valid}
    kwargs[arg_name] = torch.zeros(2, 4, dtype=bad_dtype)

    with pytest.raises(ValueError, match=arg_name):
        model.objective(**kwargs)


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize("arg_name", ["s_positive", "s_negative"])
@pytest.mark.parametrize("bad_shape", [(), (4,), (2, 1, 4), (1, 1, 2, 4)])
def test_objective_rejects_non_2d_tensors(model_kind, arg_name, bad_shape):
    """0-D, 1-D, 3-D, and 4-D state tensors must raise ValueError with parameter name."""
    model = _make_model(model_kind)
    valid = torch.zeros(2, 4)
    kwargs = {"s_positive": valid, "s_negative": valid}
    kwargs[arg_name] = torch.zeros(bad_shape)

    with pytest.raises(ValueError, match=f"{arg_name}.*2-D"):
        model.objective(**kwargs)


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize("arg_name", ["s_positive", "s_negative"])
@pytest.mark.parametrize("bad_shape", [(2, 0), (2, 3), (2, 5), (0, 5)])
def test_objective_rejects_wrong_width(model_kind, arg_name, bad_shape):
    """State width differing from num_nodes must raise ValueError with width details."""
    model = _make_model(model_kind)
    valid = torch.zeros(2, 4)
    kwargs = {"s_positive": valid, "s_negative": valid}
    kwargs[arg_name] = torch.zeros(bad_shape)

    with pytest.raises(ValueError, match=f"{arg_name}.*width 4"):
        model.objective(**kwargs)


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize(
    ("pos_rows", "neg_rows", "expected_name"),
    [
        (0, 2, "s_positive"),
        (2, 0, "s_negative"),
        (0, 0, "s_positive"),
    ],
)
def test_objective_rejects_empty_batches_instead_of_returning_nan(
    model_kind, pos_rows, neg_rows, expected_name
):
    """Empty positive or negative batches must raise ValueError rather than yield NaN."""
    model = _make_model(model_kind)
    s_pos = torch.zeros(pos_rows, 4)
    s_neg = torch.zeros(neg_rows, 4)

    with pytest.raises(ValueError, match=f"{expected_name}.*at least one sample"):
        model.objective(s_pos, s_neg)


@pytest.mark.parametrize(
    ("bad_neg", "exc_type"),
    [
        (None, TypeError),
        (torch.zeros(0, 4), ValueError),
        (torch.zeros(4), ValueError),
        (torch.zeros(2, 5), ValueError),
        (_make_special_invalid_tensor("nested_strided_ragged"), ValueError),
    ],
)
def test_objective_validates_both_arguments_before_calling_forward(bad_neg, exc_type):
    """Invalid s_negative must fail fast before forward or forward hooks run on s_positive."""
    model = _CountingBM(num_nodes=4)
    hook_calls = 0

    def _hook(_module, _inputs):
        nonlocal hook_calls
        hook_calls += 1

    handle = model.register_forward_pre_hook(_hook)
    try:
        with pytest.raises(exc_type, match="s_negative"):
            model.objective(torch.ones(2, 4), bad_neg)
    finally:
        handle.remove()

    assert model.forward_calls == 0
    assert hook_calls == 0


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize("batch_pair", [(1, 1), (1, 5), (6, 2)])
def test_objective_preserves_distinct_batch_sizes_and_exact_value(
    model_kind, batch_pair
):
    """Valid 2-D batches with equal or distinct batch sizes match manual mean difference."""
    model = _make_model(model_kind, dtype=torch.float64)
    b_pos, b_neg = batch_pair
    torch.manual_seed(42)
    s_pos = torch.randn(b_pos, 4, dtype=torch.float64)
    s_neg = torch.randn(b_neg, 4, dtype=torch.float64)

    expected = model(s_pos).mean() - model(s_neg).mean()
    actual = model.objective(s_pos, s_neg)

    assert actual.shape == ()
    assert torch.isfinite(actual)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_objective_preserves_dtypes_non_contiguous_views_and_gradients(
    model_kind, dtype
):
    """Validation preserves dtype, non-contiguous views, nn.Parameter, and autograd."""
    model = _make_model(model_kind, dtype=dtype)
    s_pos_base = torch.randn(4, 3, dtype=dtype, requires_grad=True)
    s_pos = s_pos_base.t()  # non-contiguous (3, 4)
    assert not s_pos.is_contiguous()
    s_neg = torch.nn.Parameter(torch.randn(5, 4, dtype=dtype))

    loss = model.objective(s_pos, s_neg)
    assert loss.dtype == dtype
    assert loss.requires_grad

    loss.backward()
    assert s_pos_base.grad is not None
    assert s_neg.grad is not None
    assert model.quadratic_coef.grad is not None
    assert model.linear_bias.grad is not None


def test_objective_supports_meta_device_without_data_access():
    """Metadata-only validation must work cleanly on meta tensors and models."""
    model = BoltzmannMachine(num_nodes=4, device="meta")
    s_pos = torch.empty((2, 4), device="meta")
    s_neg = torch.empty((3, 4), device="meta")

    loss = model.objective(s_pos, s_neg)
    assert loss.device.type == "meta"
    assert loss.shape == ()

    with pytest.raises(ValueError, match="s_positive.*at least one sample"):
        model.objective(torch.empty((0, 4), device="meta"), s_neg)


def test_custom_subclass_with_numpy_integral_num_nodes():
    """Subclasses setting num_nodes to a non-builtin Integral are supported."""
    model = _MinimalCustomBM(num_nodes=np.int64(4))
    result = model.objective(torch.ones(2, 4), torch.zeros(3, 4))
    torch.testing.assert_close(result, torch.tensor(4.0))

    with pytest.raises(ValueError, match="s_negative.*width 4"):
        model.objective(torch.ones(2, 4), torch.zeros(3, 5))


def test_custom_subclass_with_visible_and_hidden_counts_only():
    """Subclasses exposing num_visible + num_hidden enforce their summed width."""
    model = _VisibleHiddenOnlyBM(num_visible=2, num_hidden=3)
    result = model.objective(torch.ones(2, 5), torch.zeros(1, 5))
    torch.testing.assert_close(result, torch.tensor(5.0))

    with pytest.raises(ValueError, match="s_positive.*width 5"):
        model.objective(torch.ones(2, 4), torch.zeros(1, 5))


@pytest.mark.parametrize("bad_num_nodes", [None, True, "4"])
def test_custom_subclass_without_valid_node_count_validates_rank_and_width(
    bad_num_nodes,
):
    """Minimal subclasses without valid num_nodes validate rank, emptiness, and width parity."""
    model = _MinimalCustomBM(num_nodes=bad_num_nodes)

    # Matching non-empty 2-D batches (including integer spins if subclass allows) pass
    result = model.objective(
        torch.ones(2, 3, dtype=torch.int64),
        torch.zeros(4, 3, dtype=torch.int64),
    )
    torch.testing.assert_close(result, torch.tensor(3.0))

    with pytest.raises(ValueError, match="s_positive.*2-D.*num_units"):
        model.objective(torch.ones(3), torch.zeros(2, 3))
    with pytest.raises(ValueError, match="s_positive.*at least one state unit"):
        model.objective(torch.ones(2, 0), torch.zeros(2, 0))
    with pytest.raises(ValueError, match="s_negative.*at least one sample"):
        model.objective(torch.ones(2, 3), torch.zeros(0, 3))
    with pytest.raises(ValueError, match="same state width"):
        model.objective(torch.ones(2, 3), torch.zeros(2, 4))


@pytest.mark.parametrize("bad_width", [0, -2])
def test_custom_subclass_with_non_positive_num_nodes_raises(bad_width):
    """A corrupted non-positive num_nodes must fail cleanly rather than accept width 0."""
    model = _MinimalCustomBM(num_nodes=bad_width)
    with pytest.raises(ValueError, match="positive num_nodes"):
        model.objective(torch.ones(2, 0), torch.zeros(2, 0))


@pytest.mark.parametrize(
    ("num_visible", "num_hidden"),
    [(-2, 5), (5, -2), (0, 4), (4, 0), (0, 0)],
)
def test_custom_subclass_with_non_positive_visible_or_hidden_raises(
    num_visible, num_hidden
):
    """Non-positive num_visible or num_hidden must not be summed into a valid width."""
    model = _VisibleHiddenOnlyBM(num_visible=num_visible, num_hidden=num_hidden)
    width = max(num_visible + num_hidden, 1)
    with pytest.raises(ValueError, match="positive num_visible and num_hidden"):
        model.objective(torch.ones(2, width), torch.zeros(2, width))


@pytest.mark.parametrize("model_kind", ["bm", "rbm", "gbrbm_vis", "gbrbm_hid"])
def test_objective_supports_zero_stride_expanded_views(model_kind):
    """Zero-stride expanded views must pass validation and match materialized batches."""
    model = _make_model(model_kind, dtype=torch.float64)
    torch.manual_seed(7)
    s_pos = torch.randn(1, 4, dtype=torch.float64).expand(3, 4)
    s_neg = torch.randn(1, 4, dtype=torch.float64).expand(2, 4)
    assert s_pos.stride()[0] == 0
    assert s_neg.stride()[0] == 0

    expected = model.objective(s_pos.clone(), s_neg.clone())
    actual = model.objective(s_pos, s_neg)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("bad_pos", "bad_neg", "expected_exc"),
    [
        (None, torch.zeros(0, 4), TypeError),
        (torch.zeros(4), None, ValueError),
    ],
)
def test_objective_reports_s_positive_first_when_both_arguments_are_invalid(
    bad_pos, bad_neg, expected_exc
):
    """When both arguments are invalid, validation reports s_positive first."""
    model = _CountingBM(num_nodes=4)
    with pytest.raises(expected_exc, match="s_positive"):
        model.objective(bad_pos, bad_neg)
    assert model.forward_calls == 0
