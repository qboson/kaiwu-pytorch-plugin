# Copyright (c) 2024 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Private sampling helpers shared by the public QDiffusion model."""

from __future__ import annotations

import math
import numbers

import torch


def _validate_non_bool_int(value: int, name: str, *, minimum: int) -> int:
    """Validates an integer argument while rejecting booleans and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    int_value = int(value)
    if int_value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {int_value}.")
    return int_value


def _validate_real_scalar(value: float, name: str) -> float:
    """Validates a real scalar argument while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    return float(value)


def _validate_non_negative_finite(value: float, name: str) -> float:
    """Validates a finite non-negative real scalar."""
    float_value = _validate_real_scalar(value, name)
    if not math.isfinite(float_value) or float_value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}.")
    return float_value


def _validate_logits(logits: torch.Tensor) -> None:
    """Validates that categorical logits are a non-empty floating-point tensor."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError(
            f"logits must be a torch.Tensor, got {type(logits).__name__}."
        )
    if not torch.is_floating_point(logits):
        raise TypeError(
            f"logits must have a floating-point dtype, got {logits.dtype}."
        )
    if logits.ndim < 1:
        raise ValueError(
            f"logits must have at least 1 dimension, got {logits.ndim}D tensor."
        )
    if logits.shape[-1] == 0:
        raise ValueError(
            "logits vocabulary dimension (last axis) must be non-empty, "
            f"got shape {tuple(logits.shape)}."
        )


def restore_candidate_context(
    noisy_tokens: torch.Tensor,
    candidate_tokens: torch.Tensor,
    editable_token_mask: torch.Tensor,
) -> torch.Tensor:
    """Restores structural and fixed tokens in sampled reconstructions.

    Args:
        noisy_tokens: Current tokens supplying the fixed sequence context,
            shaped as ``[batch, seq_len]``.
        candidate_tokens: Sampled tokens shaped as ``[batch, k, seq_len]``.
        editable_token_mask: Boolean mask shaped as ``[batch, seq_len]`` marking
            positions where sampled tokens may replace context.

    Returns:
        torch.Tensor: Complete candidate sequences with fixed context preserved.
    """
    for arg_name, tensor in (
        ("noisy_tokens", noisy_tokens),
        ("candidate_tokens", candidate_tokens),
        ("editable_token_mask", editable_token_mask),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{arg_name} must be a torch.Tensor, got {type(tensor).__name__}."
            )
    if noisy_tokens.ndim != 2:
        raise ValueError(
            "noisy_tokens must be a 2D tensor [batch, seq_len], "
            f"got shape {tuple(noisy_tokens.shape)}."
        )
    if candidate_tokens.ndim != 3:
        raise ValueError(
            "candidate_tokens must be a 3D tensor [batch, k, seq_len], "
            f"got shape {tuple(candidate_tokens.shape)}."
        )
    if editable_token_mask.ndim != 2:
        raise ValueError(
            "editable_token_mask must be a 2D tensor [batch, seq_len], "
            f"got shape {tuple(editable_token_mask.shape)}."
        )
    if editable_token_mask.dtype != torch.bool:
        raise TypeError(
            "editable_token_mask must have boolean dtype (torch.bool), "
            f"got {editable_token_mask.dtype}."
        )

    batch_size, seq_len = noisy_tokens.shape
    if editable_token_mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"editable_token_mask shape {tuple(editable_token_mask.shape)} "
            f"must match noisy_tokens shape {(batch_size, seq_len)}."
        )
    if (
        candidate_tokens.shape[0] != batch_size
        or candidate_tokens.shape[2] != seq_len
    ):
        raise ValueError(
            f"candidate_tokens shape {tuple(candidate_tokens.shape)} must match "
            f"noisy_tokens batch and sequence dimensions ({batch_size}, k, {seq_len})."
        )

    return torch.where(
        editable_token_mask.unsqueeze(1),
        candidate_tokens,
        noisy_tokens.unsqueeze(1),
    )


# Skeptical-remasking helpers.

def topk_masking(
    scores: torch.Tensor,
    cutoff_len: torch.Tensor,
    stochastic: bool = False,
    temp: float = 1.0,
) -> torch.Tensor:
    """Selects the lowest-score positions used by skeptical remasking.

    Args:
        scores: Per-position scores used to rank editable token positions.
        cutoff_len: Per-sample cutoff lengths that determine how many
            positions remain masked.
        stochastic: Whether to perturb the ranking with Gumbel noise.
        temp: Noise temperature applied when ``stochastic`` is enabled.

    Returns:
        torch.Tensor: A boolean mask where ``True`` marks positions below the per-sample
        cutoff.
    """
    if stochastic:
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(scores) + 1e-8) + 1e-8)
        ranked_scores = scores + temp * gumbel_noise
    else:
        ranked_scores = scores
    sorted_scores = ranked_scores.sort(-1)[0]
    cutoff = sorted_scores.gather(dim=-1, index=cutoff_len)
    return ranked_scores < cutoff


# Categorical sampling helpers.

def sample_from_categorical(
    logits: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples tokens from categorical logits.

    Args:
        logits: Unnormalized categorical logits.
        temperature: Non-negative finite sampling temperature. ``0`` switches
            to greedy argmax decoding.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple ``(tokens, scores)``
        where ``tokens`` contains sampled token ids and ``scores`` contains
        the associated log-probability-style scores.
    """
    _validate_logits(logits)
    temp = _validate_non_negative_finite(temperature, "temperature")
    if temp > 0.0:
        dist = torch.distributions.Categorical(logits=logits.div(temp))
        tokens = dist.sample()
        scores = dist.log_prob(tokens)
    else:
        scores, tokens = logits.log_softmax(dim=-1).max(dim=-1)
    return tokens, scores


def stochastic_sample_from_categorical(
    logits: torch.Tensor,
    temperature: float = 1.0,
    noise_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies Gumbel noise before categorical sampling.

    Args:
        logits: Unnormalized categorical logits.
        temperature: Non-negative finite sampling temperature forwarded to
            :func:`sample_from_categorical`.
        noise_scale: Non-negative finite multiplicative scale for the sampled
            Gumbel noise.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple ``(tokens, scores)``
        sampled from the perturbed categorical distribution.
    """
    _validate_logits(logits)
    temp = _validate_non_negative_finite(temperature, "temperature")
    scale = _validate_non_negative_finite(noise_scale, "noise_scale")
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
    noisy_logits = logits + scale * gumbel_noise
    return sample_from_categorical(noisy_logits, temp)


def stochastic_sample_from_categorical_n(
    logits: torch.Tensor,
    temperature: float = 1.0,
    noise_scale: float = 1.0,
    n: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples multiple noisy categorical candidates.

    Args:
        logits: Unnormalized categorical logits shaped as
            ``[batch, seq_len, vocab]`` or similar.
        temperature: Non-negative finite sampling temperature forwarded to
            :func:`sample_from_categorical`.
        noise_scale: Non-negative finite multiplicative scale for the sampled
            Gumbel noise.
        n: Positive integer number of independent noisy candidate sets to draw.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple ``(tokens, scores)``
        whose leading dimension indexes the sampled candidate set.
    """
    _validate_logits(logits)
    temp = _validate_non_negative_finite(temperature, "temperature")
    scale = _validate_non_negative_finite(noise_scale, "noise_scale")
    num_samples = _validate_non_bool_int(n, "n", minimum=1)
    expanded_logits = logits.unsqueeze(0).expand(num_samples, *logits.shape)
    gumbel_noise = -torch.log(
        -torch.log(torch.rand_like(expanded_logits) + 1e-8) + 1e-8
    )
    noisy_logits = expanded_logits + scale * gumbel_noise
    return sample_from_categorical(noisy_logits, temp)


# Logit filtering helpers.

def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 0.95,
    filter_value: float = -float("Inf"),
) -> torch.Tensor:
    """Applies top-k and/or nucleus filtering to logits.

    Args:
        logits: Unnormalized categorical logits with at least 1 dimension and
            non-empty vocabulary axis.
        top_k: Non-negative integer number of highest-logit entries to retain
            per row. A value of ``0`` disables top-k filtering.
        top_p: Nucleus-filtering threshold on cumulative probability mass in
            ``(0, 1]``. A value of ``1.0`` disables nucleus filtering.
        filter_value: Replacement value written into filtered logit entries.
            Must be a real number other than ``NaN`` or ``+inf``.

    Returns:
        torch.Tensor: A tensor with the same shape and dtype as ``logits``
        where filtered entries are replaced by ``filter_value``.
    """
    _validate_logits(logits)
    validated_top_k = _validate_non_bool_int(top_k, "top_k", minimum=0)
    validated_top_p = _validate_real_scalar(top_p, "top_p")
    if not math.isfinite(validated_top_p) or not 0.0 < validated_top_p <= 1.0:
        raise ValueError(
            f"top_p must be finite and in (0, 1], got {top_p}."
        )
    validated_filter_value = _validate_real_scalar(filter_value, "filter_value")
    if math.isnan(validated_filter_value) or validated_filter_value == float("inf"):
        raise ValueError(
            f"filter_value must not be NaN or +inf, got {filter_value}."
        )

    original_shape = logits.shape
    flat_logits = logits.reshape(-1, original_shape[-1])
    if flat_logits.size(0) == 0:
        return flat_logits.clone().reshape(original_shape)

    effective_top_k = min(validated_top_k, flat_logits.size(-1))
    if effective_top_k > 0:
        threshold = torch.topk(flat_logits, effective_top_k, dim=1)[0][..., -1, None]
        flat_logits = flat_logits.masked_fill(
            flat_logits < threshold, validated_filter_value
        )

    if validated_top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(flat_logits, descending=True)
        prob_dtype = torch.promote_types(sorted_logits.dtype, torch.float32)
        cumulative_probs = torch.cumsum(
            torch.softmax(sorted_logits.to(dtype=prob_dtype), dim=-1),
            dim=-1,
        )
        sorted_indices_to_remove = cumulative_probs > validated_top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(
            sorted_indices_to_remove, validated_filter_value
        )
        flat_logits = torch.gather(sorted_logits, 1, sorted_indices.argsort(-1))
    elif effective_top_k == 0:
        flat_logits = flat_logits.clone()

    return flat_logits.reshape(original_shape)
