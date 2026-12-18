"""A broken SDK import should preserve the original dependency diagnostic."""

import importlib
import runpy
import sys
from types import SimpleNamespace

import pytest

from kaiwu.torch_plugin import _kaiwu_compat
from kaiwu.torch_plugin.optimization import qubo


@pytest.mark.parametrize("name", ["kaiwu.preprocess", "kaiwu.core"])
def test_compat_preserves_transitive_error(monkeypatch, name):
    error = ModuleNotFoundError("missing numerical library", name="numerical_backend")

    class BrokenModule:
        def find_spec(self, fullname, path, target=None):
            if fullname == name:
                raise error
            return None

    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenModule(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError) as caught:
        runpy.run_path(_kaiwu_compat.__file__)
    assert caught.value is error


@pytest.mark.parametrize("missing", [True, False])
def test_legacy_precision_helpers(monkeypatch, missing):
    legacy = SimpleNamespace(adjust_ising_matrix_precision=object(),
                             calculate_ising_matrix_bit_width=object())

    def lookup(name):
        if name == "kaiwu.preprocess":
            if missing:
                raise ModuleNotFoundError(name, name=name)
            return SimpleNamespace()
        assert name == "kaiwu.ising"
        return legacy

    monkeypatch.setattr(importlib, "import_module", lookup)
    assert qubo._get_kaiwu_precision_helpers() == (
        legacy.adjust_ising_matrix_precision, legacy.calculate_ising_matrix_bit_width
    )


def test_native_import_failure_is_not_an_api_move(monkeypatch):
    def broken(name):
        raise ImportError("shared library failed to load")

    monkeypatch.setattr(importlib, "import_module", broken)
    with pytest.raises(ImportError, match="shared library failed"):
        qubo._get_kaiwu_precision_helpers()
