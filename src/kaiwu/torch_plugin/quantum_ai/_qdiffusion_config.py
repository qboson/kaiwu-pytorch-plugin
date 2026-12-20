# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Private validation helpers for ``QDiffusionConfig`` generation settings."""

from __future__ import annotations

import math
import numbers
from typing import Any, NamedTuple

import numpy as np

_VALID_CONDITIONS = ("cond", "uncond")
_VALID_SCHEDULES = ("linear", "cosine")
_STOCHASTIC_PREFIX = "stochastic"


class ValidatedQDiffusionConfig(NamedTuple):
    """Normalized, validated generation settings extracted from a config object."""

    resample_ratio: float
    resample_top_p: float
    proposal_noise_scale: float
    condition: str
    stochastic_noise_scale: float | None
    schedule: str


def _validate_finite_real(name: str, value: Any) -> float:
    """Validates that a configuration value is a finite real scalar (not bool).

    Args:
        name: Parameter name included in error messages.
        value: Candidate parameter value.

    Returns:
        float: The validated value normalized to Python ``float``.

    Raises:
        ValueError: If ``value`` is a boolean, non-real, overflowing, or non-finite.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    try:
        numeric_value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}.") from exc
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    return numeric_value


def parse_decoding_strategy(
    decoding_strategy: Any,
) -> tuple[str, float | None, str]:
    """Validates and parses a skeptical-remasking decoding strategy string.

    Expected format: ``<prefix>-<condition>-<topk_mode>-<schedule>`` where:

    - ``prefix`` is a non-empty printable token without whitespace (e.g. ``"reparam"``)
    - ``condition`` is ``"cond"`` or ``"uncond"``
    - ``topk_mode`` is ``"deterministic"`` or ``"stochastic<scale>"`` with a
      finite non-negative ASCII floating-point ``scale``
    - ``schedule`` is ``"linear"`` or ``"cosine"``

    Args:
        decoding_strategy: Candidate decoding strategy string.

    Returns:
        tuple[str, float | None, str]: Parsed ``(condition, stochastic_noise_scale, schedule)``,
        where ``stochastic_noise_scale`` is ``None`` for ``"deterministic"`` mode.

    Raises:
        ValueError: If ``decoding_strategy`` is not a valid four-field strategy string.
    """
    if not isinstance(decoding_strategy, str):
        raise ValueError(
            "decoding_strategy must be a string with four '-'-separated fields, "
            f"got {decoding_strategy!r}."
        )
    parts = decoding_strategy.split("-")
    if len(parts) != 4:
        raise ValueError(
            "decoding_strategy must have four '-'-separated fields "
            "('<prefix>-<cond|uncond>-<deterministic|stochastic<scale>>-<linear|cosine>'), "
            f"got {decoding_strategy!r}."
        )
    prefix, condition, topk_mode, schedule = parts
    if not prefix or not prefix.isprintable() or any(ch.isspace() for ch in prefix):
        raise ValueError(
            "decoding_strategy prefix must be non-empty, printable, and without whitespace, "
            f"got {decoding_strategy!r}."
        )
    if condition not in _VALID_CONDITIONS:
        raise ValueError(
            f"decoding_strategy condition must be one of {_VALID_CONDITIONS}, "
            f"got {condition!r} in {decoding_strategy!r}."
        )
    if topk_mode == "deterministic":
        noise_scale: float | None = None
    elif topk_mode.startswith(_STOCHASTIC_PREFIX):
        suffix = topk_mode[len(_STOCHASTIC_PREFIX) :]
        if (
            not suffix
            or not suffix.isascii()
            or any(ch.isspace() for ch in suffix)
            or "_" in suffix
            or suffix.startswith("+")
        ):
            raise ValueError(
                "decoding_strategy stochastic mode must end with a finite "
                f"non-negative float, got {topk_mode!r} in {decoding_strategy!r}."
            )
        try:
            parsed_scale = float(suffix)
        except ValueError as exc:
            raise ValueError(
                "decoding_strategy stochastic mode must end with a finite "
                f"non-negative float, got {topk_mode!r} in {decoding_strategy!r}."
            ) from exc
        # Hyphens are already split out above, so parsed_scale cannot be negative.
        if not math.isfinite(parsed_scale):
            raise ValueError(
                "decoding_strategy stochastic noise scale must be finite and >= 0, "
                f"got {topk_mode!r} in {decoding_strategy!r}."
            )
        noise_scale = parsed_scale
    else:
        raise ValueError(
            "decoding_strategy top-k mode must be 'deterministic' or "
            f"'stochastic<scale>', got {topk_mode!r} in {decoding_strategy!r}."
        )
    if schedule not in _VALID_SCHEDULES:
        raise ValueError(
            f"decoding_strategy schedule must be one of {_VALID_SCHEDULES}, "
            f"got {schedule!r} in {decoding_strategy!r}."
        )
    return condition, noise_scale, schedule


def validate_qdiffusion_config(config: Any) -> ValidatedQDiffusionConfig:
    """Validates and normalizes generation settings on a QDiffusion config.

    Args:
        config: Configuration object exposing ``resample_ratio``, ``resample_top_p``,
            ``proposal_noise_scale``, and ``decoding_strategy``.

    Returns:
        ValidatedQDiffusionConfig: Validated settings with numeric thresholds
        normalized to Python ``float`` values.

    Raises:
        ValueError: If any validated generation setting is out of range or malformed.
    """
    raw_ratio = config.resample_ratio
    resample_ratio = _validate_finite_real("resample_ratio", raw_ratio)
    if not 0 <= raw_ratio <= 1:
        raise ValueError(
            f"resample_ratio must be in [0, 1], got {raw_ratio!r}."
        )

    raw_top_p = config.resample_top_p
    resample_top_p = _validate_finite_real("resample_top_p", raw_top_p)
    if not (0 < raw_top_p <= 1 and resample_top_p > 0.0):
        raise ValueError(
            f"resample_top_p must be in (0, 1], got {raw_top_p!r}."
        )

    raw_noise_scale = config.proposal_noise_scale
    proposal_noise_scale = _validate_finite_real(
        "proposal_noise_scale", raw_noise_scale
    )
    if raw_noise_scale < 0:
        raise ValueError(
            "proposal_noise_scale must be >= 0, "
            f"got {raw_noise_scale!r}."
        )

    condition, stochastic_noise_scale, schedule = parse_decoding_strategy(
        config.decoding_strategy
    )
    return ValidatedQDiffusionConfig(
        resample_ratio=resample_ratio,
        resample_top_p=resample_top_p,
        proposal_noise_scale=proposal_noise_scale,
        condition=condition,
        stochastic_noise_scale=stochastic_noise_scale,
        schedule=schedule,
    )
