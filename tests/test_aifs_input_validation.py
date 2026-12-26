# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for AIFS input-bound validation in FeatureSelectionWrapper."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.optimization.plugin import FeatureSelectionWrapper


def _make_wrapper(input_feature_axis: int = -1) -> FeatureSelectionWrapper:
    """Create a small linear FeatureSelectionWrapper on CPU."""
    return FeatureSelectionWrapper(
        nn.Linear(3, 1),
        feature_dim=3,
        input_feature_axis=input_feature_axis,
    )


def _make_loader() -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Create a deterministic two-batch toy regression loader."""
    torch.manual_seed(0)
    return [
        (torch.randn(3, 3), torch.randn(3, 1)),
        (torch.randn(2, 3), torch.randn(2, 1)),
    ]


@pytest.mark.parametrize("bad_max_samples", [0, -1, -5, True, False, 1.5, "2"])
def test_compute_mask_derivatives_rejects_invalid_max_samples(bad_max_samples) -> None:
    """Invalid max_samples must raise instead of slicing negatively or emptying."""
    wrapper = _make_wrapper()
    with pytest.raises(ValueError, match="max_samples"):
        wrapper.compute_mask_derivatives(
            _make_loader(), nn.MSELoss(), max_samples=bad_max_samples
        )


def test_compute_mask_derivatives_accepts_none_and_positive_max_samples() -> None:
    """Valid max_samples (None or positive int) compute exact derivative shapes."""
    wrapper = _make_wrapper()
    loader = _make_loader()
    grad_all, hess_all = wrapper.compute_mask_derivatives(
        loader, nn.MSELoss(), max_samples=None
    )
    grad_sub, hess_sub = wrapper.compute_mask_derivatives(
        loader, nn.MSELoss(), max_samples=2
    )
    assert grad_all.shape == (3,)
    assert hess_all.shape == (3, 3)
    assert grad_sub.shape == (3,)
    assert hess_sub.shape == (3, 3)


@pytest.mark.parametrize("bad_chunk_size", [0, -2, True, False, 1.5, "4"])
def test_compute_mask_derivatives_rejects_invalid_hessian_chunk_size(
    bad_chunk_size,
) -> None:
    """Booleans, floats, and non-positive chunk sizes must raise ValueError."""
    wrapper = _make_wrapper()
    with pytest.raises(ValueError, match="hessian_chunk_size"):
        wrapper.compute_mask_derivatives(
            _make_loader(), nn.MSELoss(), hessian_chunk_size=bad_chunk_size
        )


@pytest.mark.parametrize("bad_axis", [2, 5, -3, -5])
def test_apply_mask_rejects_out_of_range_input_feature_axis(bad_axis) -> None:
    """Out-of-range axes must raise instead of wrapping silently via modulo."""
    wrapper = _make_wrapper(input_feature_axis=bad_axis)
    features = torch.ones(4, 3)
    with pytest.raises(ValueError, match="input_feature_axis"):
        wrapper.apply_mask(features)


@pytest.mark.parametrize("valid_axis", [1, -1])
def test_apply_mask_accepts_valid_positive_and_negative_axis(valid_axis) -> None:
    """In-bounds positive and negative axes remain supported."""
    wrapper = _make_wrapper(input_feature_axis=valid_axis)
    features = torch.ones(4, 3)
    masked = wrapper.apply_mask(features)
    assert masked.shape == (4, 3)
    torch.testing.assert_close(masked, features)
