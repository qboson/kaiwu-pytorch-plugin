"""Bridge Kaiwu SDK 1.3.1 and 1.4.x interface changes."""

import importlib

import kaiwu as kw


def _optional_sdk_module(name: str):
    """Allow absent version-specific namespaces, not broken installations."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        return None


def _sdk_symbol(preferred: str, fallback: str, name: str):
    """Resolve a moved symbol across supported SDK releases."""
    symbol = getattr(_optional_sdk_module(preferred), name, None)
    if symbol is None:
        symbol = getattr(importlib.import_module(fallback), name)
    return symbol


PrecisionReducer = _sdk_symbol("kaiwu.preprocess", "kaiwu.cim", "PrecisionReducer")
qubo_matrix_to_ising_matrix = _sdk_symbol(
    "kaiwu.core", "kaiwu.conversion", "qubo_matrix_to_ising_matrix"
)

__all__ = ["PrecisionReducer", "normalize_task_mode", "qubo_matrix_to_ising_matrix"]


def normalize_task_mode(task_mode: str | None) -> str | None:
    """Translate old and new CIM mode names for the installed Kaiwu SDK.

    None preserves the SDK's default mode. Unknown modes are rejected before
    creating a cloud task, so a typo cannot select a different computation.
    """
    if task_mode is None:
        return None
    modes = {
        "quota": "OPTIMIZATION", "optimization": "OPTIMIZATION",
        "sample": "SAMPLING", "sampling": "SAMPLING",
    }
    try:
        name = modes[task_mode.lower()]
    except KeyError as error:
        raise ValueError(f"Unsupported Kaiwu task mode: {task_mode}") from error
    task_modes = getattr(kw.cim, "TaskMode", None)
    if task_modes is not None:
        return getattr(task_modes, name)
    return {"OPTIMIZATION": "quota", "SAMPLING": "sample"}[name]
