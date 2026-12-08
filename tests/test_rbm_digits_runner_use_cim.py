"""Regression tests for the RBM digits sklearn estimator contract."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("kaiwu")

# pylint: disable=wrong-import-position
from sklearn.base import clone


def load_rbm_digits_module():
    """Import the example entry point without depending on package layout."""
    root = Path(__file__).resolve().parents[1]
    src_root = root / "src"
    sys.path.insert(0, str(src_root))
    import kaiwu  # pylint: disable=import-outside-toplevel

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]

    path = root / "example/rbm_digits/rbm_digits.py"
    spec = importlib.util.spec_from_file_location("rbm_digits_estimator_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_exposes_use_cim_to_sklearn_introspection():
    """All RBMRunner constructor parameters must be readable by sklearn."""
    module = load_rbm_digits_module()
    runner = module.RBMRunner(use_cim=False)

    assert runner.get_params()["use_cim"] is False
    cloned = clone(runner)
    assert cloned.get_params()["use_cim"] is False
