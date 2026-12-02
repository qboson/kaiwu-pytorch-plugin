"""Regression tests for empty QDEQ evaluation loaders."""

# pylint: disable=import-outside-toplevel,redefined-outer-name

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("pandas")
pytest.importorskip("kaiwu")


@pytest.fixture(scope="module")
def evaluate_function():
    """Load the real ETTh1 example using the repository's local plugin source."""
    root = Path(__file__).resolve().parents[1]
    src_root = root / "src"
    sys.path.insert(0, str(src_root))
    import kaiwu

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]
    path = root / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("qdeq_etth1_evaluate_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate


class _Model:
    """Small callable model with the statistics consumed by evaluate."""

    def __init__(self):
        self.deq = SimpleNamespace(get_last_stats=lambda: {"forward_nstep": 3})

    def eval(self):
        """Match the evaluation-mode interface used by the helper."""
        return self

    def __call__(self, history):
        return torch.zeros_like(history[:, :1])


def test_evaluate_rejects_empty_loader(evaluate_function):
    """An empty evaluation split should raise a descriptive error, not divide by zero."""
    with pytest.raises(ValueError, match="loader.*at least one sample"):
        evaluate_function(_Model(), [])


def test_evaluate_keeps_metrics_for_nonempty_loader(evaluate_function):
    """The empty-loader guard must preserve the regular metric contract."""
    history = torch.zeros((2, 1, 1))
    target = torch.tensor([[[1.0]], [[3.0]]])

    metrics = evaluate_function(_Model(), [(history, target)])

    assert metrics == {"mse": 5.0, "mae": 2.0, "steps": 3.0}
