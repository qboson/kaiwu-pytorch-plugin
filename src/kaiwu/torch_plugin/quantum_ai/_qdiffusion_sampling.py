# Copyright (c) 2024 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Private sampling helpers shared by the public QDiffusion model."""

from __future__ import annotations

import math

import torch


def restore_candidate_context(
    noisy_tokens: torch.Tensor,
    candidate_tokens: torch.Tensor,
    editable_token_mask: torch.Tensor,
) -> torch.Tensor:
    """Restores structural and fixed tokens in sampled reconstructions.

    Args:
        noisy_tokens: Current tokens supplying the fixed sequence context.
        candidate_tokens: Sampled tokens shaped as ``[batch, k, seq_len]``.
        editable_token_mask: Positions where sampled tokens may replace context.

    Returns:
        torch.Tensor: Complete candidate sequences with fixed context preserved.
    """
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
        temperature: Sampling temperature. A falsy value switches to greedy
            argmax decoding.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A tuple ``(tokens, scores)``
        where ``tokens`` contains sampled token ids and ``scores`` contains
        the associated log-probability-style scores.
    """
    if temperature:
        dist = torch.distributions.Categorical(logits=logits.div(temperature))
        tokens = dist.sample()
        scores = dist.log_prob(tokens)
    else:
        scores, tokens = logits.log_softmax(dim=-1).max(dim=-1)
    return tokens, scores


def _stochastic_sample(
    logits: torch.Tensor,
    temperature: float,
    noise_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample with Gumbel noise at the requested logit temperature."""
    tempered = temperature and noise_scale and temperature > 0 and noise_scale > 0
    if tempered and not (math.isfinite(temperature) and math.isfinite(noise_scale)):
        raise ValueError("positive temperature and noise_scale must be finite")

    sampling_logits = logits
    if tempered and logits.dtype in (torch.float16, torch.bfloat16):
        sampling_logits = logits.float()
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(sampling_logits) + 1e-8) + 1e-8)
    if tempered:
        # Tempered Gumbel-max: argmax(logits / T + noise_scale * Gumbel).
        # Apply the magnitude-reducing operation first. At small temperatures,
        # centering prevents positive overflow; at large temperatures, scaling
        # first avoids overflow when subtracting opposite-sign extreme logits.
        if temperature < 1.0:
            centered = sampling_logits - sampling_logits.amax(dim=-1, keepdim=True)
            scaled = centered.div(temperature)
        else:
            scaled = sampling_logits.div(temperature)
            scaled = scaled - scaled.amax(dim=-1, keepdim=True)
        tempered_logits = scaled + noise_scale * gumbel_noise
        scores, tokens = tempered_logits.log_softmax(dim=-1).max(dim=-1)
        if not torch.isfinite(scores).all():
            raise ValueError("tempered sampling requires finite scores for every logit row")
        return tokens, scores.to(logits.dtype)
    noisy_logits = logits + noise_scale * gumbel_noise
    return sample_from_categorical(noisy_logits, temperature)


def stochastic_sample_from_categorical(
    logits: torch.Tensor,
    temperature: float = 1.0,
    noise_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies Gumbel noise before categorical sampling.

    Args:
        logits: Unnormalized categorical logits.
        temperature: Scales the logits before Gumbel noise. For positive
            temperature ``T`` and positive noise scale ``s``, the marginal
            token distribution is ``softmax(logits / (T * s))``. A falsy
            temperature keeps the untempered noisy argmax path.
        noise_scale: Multiplicative Gumbel scale. Zero noise with a positive
            temperature retains ordinary tempered categorical sampling as a
            separate mode with marginal law ``softmax(logits / T)``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Token IDs and per-token scores.
        In Gumbel-max modes, scores are the winning perturbed log-softmax
        values used as remasking confidence. The marginal token law is given
        by the formula above.
    """
    return _stochastic_sample(logits, temperature, noise_scale)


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
        temperature: Scales the logits before Gumbel noise. With positive
            temperature ``T`` and noise scale ``s`` the marginal token law is
            ``softmax(logits / (T * s))``. A falsy temperature keeps the
            untempered noisy argmax path.
        noise_scale: Multiplicative Gumbel scale. Zero noise with a positive
            temperature retains the separate ordinary categorical mode.
        n: Number of independent noisy candidate sets to draw.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Token IDs and scores with a leading
        candidate dimension. Scores in Gumbel-max modes are perturbed
        log-softmax confidence values for remasking.
    """
    expanded_logits = logits.unsqueeze(0).expand(n, *logits.shape)
    return _stochastic_sample(expanded_logits, temperature, noise_scale)


# Logit filtering helpers.

def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 0.95,
    filter_value: float = -float("Inf"),
) -> torch.Tensor:
    """Applies top-k and/or nucleus filtering to logits.

    Args:
        logits: Unnormalized categorical logits.
        top_k: Number of highest-logit entries to retain per row. A value of
            ``0`` disables top-k filtering.
        top_p: Nucleus-filtering threshold on cumulative probability mass.
        filter_value: Replacement value written into filtered logit entries.

    Returns:
        torch.Tensor: A tensor with the same shape as ``logits`` where filtered entries are
        replaced by ``filter_value``.
    """
    original_shape = logits.shape
    flat_logits = logits.reshape(-1, original_shape[-1])
    assert flat_logits.dim() == 2

    top_k = min(top_k, flat_logits.size(-1))
    if top_k > 0:
        indices_to_remove = (
            flat_logits < torch.topk(flat_logits, top_k, dim=1)[0][..., -1, None]
        )
        flat_logits[indices_to_remove] = filter_value

    sorted_logits, sorted_indices = torch.sort(flat_logits, descending=True)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    sorted_logits[sorted_indices_to_remove] = filter_value
    restored_logits = torch.gather(sorted_logits, 1, sorted_indices.argsort(-1))
    return restored_logits.reshape(original_shape)
