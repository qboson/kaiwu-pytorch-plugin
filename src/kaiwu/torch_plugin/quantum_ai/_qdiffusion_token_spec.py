# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Validation helpers for QDiffusion special-token specifications."""

from __future__ import annotations

import numbers
from typing import Any

_MAX_INT64_TOKEN_ID = (1 << 63) - 1
_REQUIRED_TOKEN_ID_FIELDS = ("mask_id", "pad_id", "bos_id", "eos_id")


def _validate_token_id(value: Any, name: str) -> int:
    """Validate and normalize a single non-negative int64-compatible token id.

    Args:
        value: Candidate token id value.
        name: Field name used in error messages.

    Returns:
        int: Normalized plain Python ``int`` in ``[0, 2**63 - 1]``.

    Raises:
        ValueError: If ``value`` is a ``bool``, not an integral value, negative,
            or exceeds signed 64-bit integer range.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f"{name} must be a non-negative integer, "
            f"got {value!r} ({type(value).__name__})"
        )
    normalized = int(value)
    if normalized < 0:
        raise ValueError(
            f"{name} must be a non-negative integer, got {normalized}"
        )
    if normalized > _MAX_INT64_TOKEN_ID:
        raise ValueError(
            f"{name} must fit in signed 64-bit integer range "
            f"(<= {_MAX_INT64_TOKEN_ID}), got {normalized}"
        )
    return normalized


def validate_sequence_token_spec(spec: Any) -> None:
    """Validate and normalize all special-token ids on a ``SequenceTokenSpec``.

    Every required id (``mask_id``, ``pad_id``, ``bos_id``, ``eos_id``) and the
    optional ``x_id`` (when not ``None``) must be a non-negative signed 64-bit
    integer, and all configured ids must be pairwise distinct. Valid integral
    values (such as ``numpy.integer`` or ``int`` subclasses) are normalized in
    place to plain Python ``int`` so downstream PyTorch tensor indexing and
    ``masked_fill`` calls remain safe.

    Args:
        spec: ``SequenceTokenSpec`` instance being initialized.

    Raises:
        ValueError: If any token id is invalid or duplicated across fields.
    """
    normalized_ids: dict[str, int] = {}
    for field_name in _REQUIRED_TOKEN_ID_FIELDS:
        normalized_ids[field_name] = _validate_token_id(
            getattr(spec, field_name), field_name
        )

    if spec.x_id is not None:
        normalized_ids["x_id"] = _validate_token_id(spec.x_id, "x_id")

    seen: dict[int, str] = {}
    for field_name, token_id in normalized_ids.items():
        previous = seen.get(token_id)
        if previous is not None:
            raise ValueError(
                f"Duplicate special token id {token_id} shared by "
                f"{previous} and {field_name}; special token ids must be "
                f"pairwise distinct"
            )
        seen[token_id] = field_name

    for field_name, token_id in normalized_ids.items():
        object.__setattr__(spec, field_name, token_id)
