"""Input validation for :class:`QDiffusion` decoding entry points."""

from __future__ import annotations

from numbers import Integral

import torch


def validate_initialize_inputs(input_tokens, max_steps) -> None:
    """Validate the arguments of ``QDiffusion.initialize_state``.

    ``generate`` calls ``initialize_state``, so both entry points enforce
    these contracts before any decoding work starts.

    Args:
        input_tokens: Initial token tensor of shape ``(batch, tokens)``.
        max_steps: Planned number of decode iterations.

    Returns:
        None.

    Raises:
        TypeError: If ``input_tokens`` is not a tensor, or ``max_steps`` is a
            bool or not an integer.
        ValueError: If ``input_tokens`` is not 2-D, or if ``max_steps`` is
            negative.
    """
    if not isinstance(input_tokens, torch.Tensor):
        raise TypeError(
            "input_tokens must be a 2-D torch.Tensor, got "
            f"{type(input_tokens).__name__}"
        )
    if input_tokens.ndim != 2:
        raise ValueError(
            "input_tokens must be a 2-D tensor of shape (batch, tokens), "
            f"got shape {tuple(input_tokens.shape)}"
        )
    if isinstance(max_steps, bool) or not isinstance(max_steps, Integral):
        raise TypeError(
            "max_steps must be a non-negative integer, got "
            f"{type(max_steps).__name__}: {max_steps!r}"
        )
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps!r}")
