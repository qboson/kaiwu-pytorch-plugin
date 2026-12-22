# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Validation helpers for QDiffusion.energy token batch inputs."""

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


def _validate_token_batch(tokens: object, name: str) -> torch.Tensor:
    """Validate one 2D dense integer token tensor."""
    if not _is_dense_strided_tensor(tokens):
        raise TypeError(
            f"{name} must be a dense strided non-quantized torch.Tensor."
        )
    if (
        tokens.dtype == torch.bool
        or tokens.is_floating_point()
        or tokens.is_complex()
    ):
        raise TypeError(
            f"{name} must be an integer token tensor, got dtype {tokens.dtype}."
        )
    if tokens.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D tensor of shape (batch_size, seq_len), "
            f"got shape {tuple(tokens.shape)}."
        )
    return tokens


def validate_energy_inputs(
    noisy_tokens: object,
    candidate_tokens: object,
    attention_mask: object = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Validate token batches and optional attention mask passed to ``QDiffusion.energy``.

    Args:
        noisy_tokens: Conditioning noisy token tensor expected to be 2D integer.
        candidate_tokens: Candidate token tensor expected to be 2D integer with
            the same batch size as ``noisy_tokens``.
        attention_mask: Optional dense 2D non-complex mask matching
            ``candidate_tokens.shape``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: The validated
        ``(noisy_tokens, candidate_tokens, attention_mask)`` tuple unchanged.

    Raises:
        TypeError: If any input is not a dense strided non-quantized tensor with
            a compatible dtype.
        ValueError: If token ranks are not 2D, batch sizes differ, or
            ``attention_mask`` shape does not match ``candidate_tokens.shape``.
    """
    valid_noisy = _validate_token_batch(noisy_tokens, "noisy_tokens")
    valid_candidate = _validate_token_batch(candidate_tokens, "candidate_tokens")
    if valid_noisy.size(0) != valid_candidate.size(0):
        raise ValueError(
            "noisy_tokens and candidate_tokens must have the same batch size, "
            f"got {valid_noisy.size(0)} and {valid_candidate.size(0)}."
        )
    if attention_mask is None:
        return valid_noisy, valid_candidate, None
    if not _is_dense_strided_tensor(attention_mask):
        raise TypeError(
            "attention_mask must be a dense strided non-quantized torch.Tensor."
        )
    if attention_mask.is_complex():
        raise TypeError(
            f"attention_mask must not have a complex dtype, got {attention_mask.dtype}."
        )
    if attention_mask.ndim != 2 or tuple(attention_mask.shape) != tuple(
        valid_candidate.shape
    ):
        raise ValueError(
            f"attention_mask must have shape {tuple(valid_candidate.shape)} "
            f"matching candidate_tokens, got shape {tuple(attention_mask.shape)}."
        )
    return valid_noisy, valid_candidate, attention_mask
