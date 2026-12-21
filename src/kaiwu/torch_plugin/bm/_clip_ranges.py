# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Validation helpers for Boltzmann Machine parameter clipping ranges."""

from collections.abc import Mapping, MappingView, Set as AbstractSet
from itertools import islice
import math
import numbers

import numpy as np
import torch


def _extract_raw_bounds(bounds, name: str) -> list:
    """Extract 1 or 2 raw bound items from ``bounds`` without mutating inputs."""
    if isinstance(
        bounds,
        (str, bytes, bytearray, memoryview, Mapping, MappingView, AbstractSet),
    ):
        raise ValueError(f"{name} must be an iterable of 1 or 2 finite real bounds")
    if isinstance(bounds, torch.Tensor):
        if bounds.ndim != 1:
            raise ValueError(
                f"{name} must be a 1-D sequence of 1 or 2 finite real bounds"
            )
        if bounds.numel() not in (1, 2):
            raise ValueError(
                f"{name} must contain 1 or 2 bounds, got {bounds.numel()}"
            )
        if (
            bounds.dtype == torch.bool
            or bounds.is_complex()
            or bounds.layout != torch.strided
            or bounds.is_meta
        ):
            raise ValueError(f"{name} bounds must be finite real numbers")
        return bounds.detach().cpu().tolist()
    if isinstance(bounds, np.ndarray):
        if bounds.ndim != 1:
            raise ValueError(
                f"{name} must be a 1-D sequence of 1 or 2 finite real bounds"
            )
        if bounds.size not in (1, 2):
            raise ValueError(
                f"{name} must contain 1 or 2 bounds, got {bounds.size}"
            )
        if np.ma.is_masked(bounds):
            raise ValueError(f"{name} bounds must be finite real numbers")
        return list(bounds)
    try:
        iterator = iter(bounds)
    except TypeError as exc:
        raise ValueError(
            f"{name} must be an iterable of 1 or 2 finite real bounds"
        ) from exc
    items = list(islice(iterator, 3))
    if len(items) not in (1, 2):
        raise ValueError(f"{name} must contain 1 or 2 bounds")
    return items


def _validate_bound_scalar(value, name: str) -> tuple[numbers.Real, float]:
    """Validate a single clip bound and return ``(exact_value, float_value)``."""
    if isinstance(value, torch.Tensor):
        if (
            value.ndim != 0
            or value.dtype == torch.bool
            or value.is_complex()
            or value.layout != torch.strided
            or value.is_meta
        ):
            raise ValueError(f"{name} bounds must be finite real numbers")
        exact = value.detach().cpu().item()
    elif isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} bounds must be finite real numbers")
    elif isinstance(value, (np.integer, np.floating)):
        exact = value.item()
    else:
        exact = value

    try:
        numeric = float(exact)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} bounds must be finite real numbers") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} bounds must be finite real numbers")
    return exact, numeric


def validate_clip_range(
    bounds,
    name: str,
    dtype: torch.dtype | None = None,
) -> tuple[float, ...]:
    """Validate a 1- or 2-bound clip range and normalize it to finite floats.

    Args:
        bounds: Iterable containing 1 bound ``(min,)`` or 2 bounds ``(min, max)``.
        name: Parameter name used in error messages.
        dtype: Optional target tensor dtype whose finite range must contain all bounds.

    Returns:
        tuple[float, ...]: Tuple of 1 or 2 validated finite ``float`` bounds.

    Raises:
        ValueError: If ``bounds`` does not contain 1 or 2 finite real bounds,
            if ``min > max``, or if any bound exceeds the finite range of ``dtype``.
    """
    raw_items = _extract_raw_bounds(bounds, name)
    validated = [_validate_bound_scalar(item, name) for item in raw_items]
    exact_values = [pair[0] for pair in validated]
    numeric_values = tuple(pair[1] for pair in validated)

    try:
        if len(exact_values) == 2 and exact_values[0] > exact_values[1]:
            raise ValueError(
                f"{name} must satisfy min <= max, got ({exact_values[0]}, {exact_values[1]})"
            )

        if dtype is not None and dtype.is_floating_point:
            finfo = torch.finfo(dtype)
            for exact_val in exact_values:
                if exact_val < finfo.min or exact_val > finfo.max:
                    raise ValueError(
                        f"{name} bounds must be within the finite range of {dtype}"
                    )
    except TypeError as exc:
        raise ValueError(f"{name} bounds must be finite real numbers") from exc

    return numeric_values


def clip_bm_parameters(model: torch.nn.Module, h_range, j_range) -> None:
    """Validate clip ranges and clip ``linear_bias`` and ``quadratic_coef`` atomically."""
    linear_bias = model.get_parameter("linear_bias")
    quadratic_coef = model.get_parameter("quadratic_coef")
    h_bounds = validate_clip_range(h_range, "h_range", dtype=linear_bias.dtype)
    j_bounds = validate_clip_range(j_range, "j_range", dtype=quadratic_coef.dtype)
    linear_bias.data.clamp_(*h_bounds)
    quadratic_coef.data.clamp_(*j_bounds)
