"""Utility helpers for Q-Diffusion DPLM example workflows."""

# pylint: disable=undefined-all-variable
__all__ = [
    "build_dplm_qdiffusion",
    "build_qdiffusion",
]


def __getattr__(name: str):
    """Lazily expose DPLM builder helpers without pulling in optional deps."""
    if name in __all__:
        from . import dplm_builder  # pylint: disable=import-outside-toplevel

        return getattr(dplm_builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
