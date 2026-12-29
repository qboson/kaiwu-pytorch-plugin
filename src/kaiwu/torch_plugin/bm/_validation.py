# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Shared constructor validation helpers for Boltzmann machine models."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def validate_positive_size(name: str, value) -> int:
    """Validate and normalize a positive integer model dimension.

    Accepts Python ``int``, ``numpy.integer``, and base-10 integer strings
    (rejecting booleans, floats, non-numeric inputs, and values ``<= 0``).

    Args:
        name (str): Parameter name included in error messages.
        value: Candidate dimension value supplied to a model constructor.

    Returns:
        int: Validated positive Python ``int``.

    Raises:
        ValueError: If ``value`` is a boolean, float, non-integer string,
            non-numeric object, or non-positive integer.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if isinstance(value, (int, np.integer)):
        size = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        try:
            size = int(stripped)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a positive integer, got {value!r}"
            ) from exc
    else:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")

    if size <= 0:
        raise ValueError(f"{name} must be a positive integer (> 0), got {value!r}")
    return size


def validate_parameter_tensor(
    name: str,
    value,
    expected_shape: Sequence[int],
) -> torch.Tensor | None:
    """Validate an optional initial parameter tensor supplied to a constructor.

    Args:
        name (str): Parameter name included in error messages.
        value: ``None`` or a candidate ``torch.Tensor``.
        expected_shape (Sequence[int]): Exact required tensor shape.

    Returns:
        torch.Tensor | None: The original tensor unchanged, or ``None``.

    Raises:
        TypeError: If ``value`` is not ``None`` and not a ``torch.Tensor``.
        ValueError: If ``value`` does not match ``expected_shape``.
    """
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor (use torch.as_tensor(...) to "
            f"convert array-like inputs), got {type(value).__name__}"
        )
    expected = tuple(expected_shape)
    actual = tuple(value.shape)
    if actual != expected:
        raise ValueError(
            f"{name} must have shape {expected}, got {actual}"
        )
    return value
