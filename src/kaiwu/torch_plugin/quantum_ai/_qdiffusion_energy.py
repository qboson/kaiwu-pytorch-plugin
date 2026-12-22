# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Validation helpers for QDiffusion EnergyModel hidden-state sampling."""

from __future__ import annotations

import numbers

import torch


def _normalize_expected_width(expected_width: object) -> int | None:
    """Return an integer node width when available, else None."""
    if isinstance(expected_width, numbers.Integral) and not isinstance(
        expected_width, bool
    ):
        return int(expected_width)
    return None


def _is_dense_strided_tensor(tensor: object) -> bool:
    """Return whether ``tensor`` is a dense strided, non-nested, non-quantized tensor."""
    return (
        isinstance(tensor, torch.Tensor)
        and not tensor.is_nested
        and tensor.layout == torch.strided
        and not tensor.is_quantized
    )


def _is_dense_real_tensor(tensor: object) -> bool:
    """Return whether ``tensor`` is a dense real-valued numeric tensor."""
    return (
        _is_dense_strided_tensor(tensor)
        and tensor.dtype != torch.bool
        and not tensor.is_complex()
    )


def resolve_expected_num_nodes(model: object) -> int | None:
    """Resolve expected total BM node count from ``energy_bm`` or visible/hidden dims."""
    energy_bm = getattr(model, "energy_bm", None)
    width = _normalize_expected_width(getattr(energy_bm, "num_nodes", None))
    if width is not None:
        return width
    bm_visible = _normalize_expected_width(getattr(model, "bm_num_visible", None))
    bm_hidden = _normalize_expected_width(getattr(model, "bm_num_hidden", None))
    if bm_visible is not None and bm_hidden is not None:
        return bm_visible + bm_hidden
    return None


def validate_sampled_hidden_states(
    sampled_states: object,
    sample_index: int,
    expected_num_nodes: object = None,
) -> None:
    """Validate one per-sample tensor returned by ``condition_sample``.

    Args:
        sampled_states: Output returned by ``energy_bm.condition_sample``.
        sample_index: Zero-based visible-batch index being sampled.
        expected_num_nodes: Optional expected feature width (number of BM nodes).

    Raises:
        RuntimeError: If ``sampled_states`` is not a non-empty dense 2D real tensor
            with the expected node width.
    """
    if not _is_dense_real_tensor(sampled_states):
        raise RuntimeError(
            f"Sampler returned invalid hidden states for visible sample {sample_index}: "
            "expected a dense 2D real-valued torch.Tensor."
        )
    if sampled_states.ndim != 2:
        raise RuntimeError(
            f"Sampler returned invalid hidden states for visible sample {sample_index}: "
            f"expected a 2D tensor, got shape {tuple(sampled_states.shape)}."
        )
    if sampled_states.size(0) == 0:
        raise RuntimeError(
            f"Sampler returned no solutions for visible sample {sample_index}."
        )
    width = _normalize_expected_width(expected_num_nodes)
    if width is not None and sampled_states.size(1) != width:
        raise RuntimeError(
            f"Sampler returned hidden states with width {sampled_states.size(1)} "
            f"for visible sample {sample_index}, expected {width}."
        )


def validate_sampled_splits(
    full_states: object,
    split_sizes: object,
    expected_batch_size: int,
    expected_num_nodes: object = None,
    bm_num_visible: object = None,
) -> list[int]:
    """Validate batched sampled states and per-sample split sizes before scoring.

    Args:
        full_states: Concatenated sampled states returned by ``sample_hidden_state``.
        split_sizes: Per-sample row counts aligned with ``visible_state``.
        expected_batch_size: Number of visible samples being scored.
        expected_num_nodes: Optional expected feature width (number of BM nodes).
        bm_num_visible: Optional visible node count requiring non-empty hidden columns.

    Returns:
        list[int]: Validated positive integer split sizes.

    Raises:
        RuntimeError: If states or split sizes are malformed, non-dense, empty,
            negative, or inconsistent with the sampled row count or width.
    """
    if not _is_dense_real_tensor(full_states) or full_states.ndim != 2:
        raise RuntimeError(
            "sample_hidden_state must return a dense 2D real-valued torch.Tensor of full states."
        )
    if (
        not _is_dense_strided_tensor(split_sizes)
        or split_sizes.ndim != 1
        or split_sizes.dtype == torch.bool
        or split_sizes.is_floating_point()
        or split_sizes.is_complex()
    ):
        raise RuntimeError(
            "sample_hidden_state must return a dense 1D integer torch.Tensor of split sizes."
        )
    if split_sizes.numel() != expected_batch_size:
        raise RuntimeError(
            f"sample_hidden_state returned {split_sizes.numel()} split sizes "
            f"for {expected_batch_size} visible samples."
        )
    counts = [int(count) for count in split_sizes.tolist()]
    for sample_index, count in enumerate(counts):
        if count == 0:
            raise RuntimeError(
                f"Sampler returned no solutions for visible sample {sample_index}."
            )
        if count < 0:
            raise RuntimeError(
                f"Invalid negative split size {count} for visible sample {sample_index}."
            )
    total_rows = sum(counts)
    if total_rows != full_states.size(0):
        raise RuntimeError(
            f"sample_hidden_state returned {full_states.size(0)} rows, "
            f"expected {total_rows} from split_sizes."
        )
    width = _normalize_expected_width(expected_num_nodes)
    if width is not None and full_states.size(1) != width:
        raise RuntimeError(
            f"sample_hidden_state returned states with width {full_states.size(1)}, "
            f"expected {width}."
        )
    visible_width = _normalize_expected_width(bm_num_visible)
    if visible_width is not None and full_states.size(1) <= visible_width:
        raise RuntimeError(
            f"sample_hidden_state returned states with width {full_states.size(1)}, "
            f"expected more than bm_num_visible ({visible_width}) columns."
        )
    return counts


def validate_energy_sample(
    model: object,
    sampled_states: object,
    sample_index: int,
) -> None:
    """Validate one per-sample condition_sample output against an EnergyModel."""
    validate_sampled_hidden_states(
        sampled_states,
        sample_index,
        resolve_expected_num_nodes(model),
    )


def validate_energy_splits(
    model: object,
    full_states: object,
    split_sizes: object,
    expected_batch_size: int,
) -> list[int]:
    """Validate batched sampled states and split sizes against an EnergyModel."""
    return validate_sampled_splits(
        full_states,
        split_sizes,
        expected_batch_size,
        resolve_expected_num_nodes(model),
        getattr(model, "bm_num_visible", None),
    )
