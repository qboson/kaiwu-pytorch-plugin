# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Validation helpers for QDiffusion training objectives."""

from __future__ import annotations

import torch


def _is_dense_strided_tensor(tensor: object) -> bool:
    """Return whether ``tensor`` is a dense strided, non-nested, non-quantized tensor."""
    return (
        isinstance(tensor, torch.Tensor)
        and not tensor.is_nested
        and tensor.layout == torch.strided
        and not tensor.is_quantized
    )


def validate_objective_targets(targets: object) -> torch.Tensor:
    """Validate the ``batch['targets']`` tensor passed to ``QDiffusion.objective``.

    Args:
        targets: Target token tensor expected to have shape ``(batch_size, seq_len)``
            with an integer dtype, ``batch_size > 0``, and ``seq_len > 0``.

    Returns:
        torch.Tensor: The validated ``targets`` tensor unchanged.

    Raises:
        TypeError: If ``targets`` is not a dense strided non-quantized integer
            ``torch.Tensor``.
        ValueError: If ``targets`` is not 2D or has zero batch size or sequence length.
    """
    if not _is_dense_strided_tensor(targets):
        raise TypeError(
            "batch['targets'] must be a dense strided non-quantized torch.Tensor."
        )
    if (
        targets.dtype == torch.bool
        or targets.is_floating_point()
        or targets.is_complex()
    ):
        raise TypeError(
            f"batch['targets'] must be an integer token tensor, got dtype {targets.dtype}."
        )
    if targets.ndim != 2:
        raise ValueError(
            "batch['targets'] must be a 2D tensor of shape (batch_size, seq_len), "
            f"got shape {tuple(targets.shape)}."
        )
    if targets.size(0) == 0:
        raise ValueError(
            "batch['targets'] must have a non-empty batch dimension (got batch_size=0)."
        )
    if targets.size(1) == 0:
        raise ValueError(
            "batch['targets'] must have a positive sequence length (got seq_len=0)."
        )
    return targets
