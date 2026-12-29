"""Bridge Kaiwu SDK 1.3.1 and 1.4.x interface changes."""

from enum import Enum
from typing import Any

import kaiwu as kw

try:
    from kaiwu.preprocess import PrecisionReducer
except ImportError:
    from kaiwu.cim import PrecisionReducer

try:
    from kaiwu.core import qubo_matrix_to_ising_matrix
except ImportError:
    from kaiwu.conversion import qubo_matrix_to_ising_matrix

__all__ = ["PrecisionReducer", "normalize_task_mode", "qubo_matrix_to_ising_matrix"]

_TASK_MODE_ALIASES = {
    "quota": "OPTIMIZATION",
    "optimization": "OPTIMIZATION",
    "sample": "SAMPLING",
    "sampling": "SAMPLING",
}

_LEGACY_TASK_MODES = {
    "OPTIMIZATION": "quota",
    "SAMPLING": "sample",
}


def normalize_task_mode(task_mode: Any) -> Any:
    """Translate old and new CIM mode names for the installed Kaiwu SDK.

    Accepts ``None``, mode name strings (case-insensitive, surrounding
    whitespace ignored), string-valued ``Enum`` members, and instances of the
    installed SDK's ``TaskMode`` enum. ``None`` preserves the SDK's default
    mode. Unknown modes and invalid types are rejected before creating a cloud
    task, so a typo or misconfigured value cannot silently select a different
    computation.

    Args:
        task_mode: Mode identifier (``"optimization"``, ``"quota"``,
            ``"sampling"``, ``"sample"``), an ``Enum`` wrapping one of those
            names, or ``None``.

    Returns:
        The normalized mode value expected by the installed Kaiwu SDK, or
        ``None`` when ``task_mode`` is ``None``.

    Raises:
        TypeError: If ``task_mode`` is not ``None``, a ``str``, or a supported
            ``Enum`` member.
        ValueError: If ``task_mode`` is not a recognized Kaiwu CIM task mode.
    """
    if task_mode is None:
        return None

    task_modes = getattr(kw.cim, "TaskMode", None)
    raw_mode = task_mode
    if isinstance(task_mode, Enum):
        if isinstance(task_mode.value, str):
            raw_mode = task_mode.value
        elif (
            isinstance(task_modes, type)
            and issubclass(task_modes, Enum)
            and isinstance(task_mode, task_modes)
        ):
            raw_mode = task_mode.name
        else:
            raise TypeError(
                "Kaiwu task mode Enum value must be a string; "
                f"got {type(task_mode.value).__name__}"
            )

    if not isinstance(raw_mode, str):
        raise TypeError(
            "Kaiwu task mode must be a string, Enum, or None; "
            f"got {type(task_mode).__name__}"
        )

    normalized = raw_mode.strip().lower()
    try:
        name = _TASK_MODE_ALIASES[normalized]
    except KeyError as error:
        raise ValueError(f"Unsupported Kaiwu task mode: {task_mode!r}") from error

    if task_modes is not None and hasattr(task_modes, name):
        return getattr(task_modes, name)
    return _LEGACY_TASK_MODES[name]
