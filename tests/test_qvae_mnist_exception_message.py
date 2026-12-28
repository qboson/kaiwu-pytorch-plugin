"""Regression tests for qvae_mnist custom exception messages."""

import builtins
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


EXCEPTION_PATH = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qvae_mnist"
    / "utils"
    / "exception.py"
)


def _load_exception_module():
    package = types.ModuleType("qvae_utils")
    package.__path__ = []
    logging_mod = types.ModuleType("qvae_utils.logging")
    logging_mod.get_logger = lambda name: MagicMock()
    fake = {
        "qvae_utils": package,
        "qvae_utils.logging": logging_mod,
    }
    spec = importlib.util.spec_from_file_location("qvae_utils.exception", EXCEPTION_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fake):
        sys.modules["qvae_utils.exception"] = module
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    ["ArgumentError", "BuildError", "SizeError", "TypeError", "ValueError"],
)
def test_custom_exception_preserves_message(name):
    module = _load_exception_module()
    error = getattr(module, name)("boom")

    assert error.args == ("boom",)
    assert str(error) == "boom"


def test_custom_exception_keeps_builtin_base_types():
    module = _load_exception_module()

    assert isinstance(module.TypeError("bad type"), builtins.TypeError)
    assert isinstance(module.ValueError("bad value"), builtins.ValueError)
    assert isinstance(module.BuildError("missing build"), module.Error)
