# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Validation helpers for QUBO solver keyword options."""

from __future__ import annotations

import inspect

import kaiwu as kw

_FIXED_SOLVER_OPTIONS: dict[str, frozenset[str]] = {
    "local_search": frozenset({"max_iter"}),
    "kaiwu_cim": frozenset(
        {
            "target_precision",
            "max_bits",
            "max_precision",
            "precision_step",
            "sample_number",
            "save_dir",
            "cleanup_records",
            "project_no",
            "task_mode",
            "interval",
        }
    ),
}
_SA_SOLVER_BASE_OPTIONS: dict[str, frozenset[str]] = {
    "sa": frozenset({"max_iter", "random_state"}),
    "split_sa": frozenset(
        {
            "target_precision",
            "max_bits",
            "max_precision",
            "precision_step",
            "vote",
            "random_state",
            "max_iter",
        }
    ),
}
_SA_RESERVED_OPTIONS: dict[str, frozenset[str]] = {
    "sa": frozenset({"ising_matrix", "initial_binary"}),
    "split_sa": frozenset({"ising_matrix"}),
}
_SUPPORTED_SOLVERS: frozenset[str] = frozenset(_FIXED_SOLVER_OPTIONS) | frozenset(
    _SA_SOLVER_BASE_OPTIONS
)


def _sa_optimizer_options(kaiwu_module: object) -> frozenset[str] | None:
    """Return accepted keyword names of SimulatedAnnealingOptimizer, or None for **kwargs."""
    classical = getattr(kaiwu_module, "classical", None)
    optimizer_cls = getattr(classical, "SimulatedAnnealingOptimizer", None)
    if optimizer_cls is None:
        return None
    try:
        signature = inspect.signature(optimizer_cls)
    except (TypeError, ValueError):
        return None
    params = tuple(signature.parameters.values())
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params):
        return None
    return frozenset(
        param.name
        for param in params
        if param.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )


def validate_solver_options(
    solver_name: str,
    solver_kwargs: dict[str, object],
    *,
    kaiwu_module: object = kw,
) -> None:
    """Validate keyword options for ``solver_name`` before QUBO conversion or solving.

    Args:
        solver_name: Validated solver name from ``AVAILABLE_SOLVERS``.
        solver_kwargs: Keyword arguments forwarded to ``solve_qubo``.
        kaiwu_module: Kaiwu module providing ``classical.SimulatedAnnealingOptimizer``.

    Raises:
        ValueError: If ``solver_name`` or any option is unsupported.
    """
    if solver_name not in _SUPPORTED_SOLVERS:
        supported_solvers = ", ".join(sorted(_SUPPORTED_SOLVERS))
        raise ValueError(
            f"Unsupported solver {solver_name!r}. Supported solvers: {supported_solvers}"
        )
    if not solver_kwargs:
        return
    allowed = _FIXED_SOLVER_OPTIONS.get(solver_name)
    if allowed is None:
        optimizer_options = _sa_optimizer_options(kaiwu_module)
        reserved = _SA_RESERVED_OPTIONS[solver_name]
        if optimizer_options is None:
            bad_reserved = sorted(set(solver_kwargs) & reserved)
            if bad_reserved:
                raise ValueError(
                    f"Unsupported option(s) for solver {solver_name!r}: "
                    f"{', '.join(bad_reserved)}."
                )
            return
        allowed = (_SA_SOLVER_BASE_OPTIONS[solver_name] | optimizer_options) - reserved
    unsupported = sorted(set(solver_kwargs) - allowed)
    if unsupported:
        supported = ", ".join(sorted(allowed))
        raise ValueError(
            f"Unsupported option(s) for solver {solver_name!r}: "
            f"{', '.join(unsupported)}. Supported options: {supported}"
        )
