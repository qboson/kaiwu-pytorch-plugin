"""Regression tests for the QDEQ forecaster history-length contract."""

# pylint: disable=import-outside-toplevel,redefined-outer-name

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("kaiwu")


@pytest.fixture(scope="module")
def forecaster_class():
    """Load the real forecaster implementation from this checkout."""
    root = Path(__file__).resolve().parents[1]
    src_root = root / "src"
    sys.path.insert(0, str(src_root))
    import kaiwu

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]
    path = root / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("qdeq_etth1_history_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DEQForecaster, module.build_config


def test_forecaster_rejects_history_with_a_different_length(forecaster_class):
    """Point out a checkpoint/look-back mismatch before the projection fails."""
    model_type, build_config = forecaster_class
    model = model_type(
        seq_len=96,
        pred_len=24,
        sampler=None,
        config=build_config(),
        d_model=8,
        n_heads=2,
        d_ff=16,
    )
    history = torch.zeros((2, 48, 7))

    with pytest.raises(ValueError, match=r"seq_len=96.*48"):
        model(history)
