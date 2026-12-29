"""ETTh1 windows must follow the logical sensor order of NumPy arrays."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def windows():
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("window_layout", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ETTh1Windows


@pytest.mark.parametrize("layout", ["reversed", "swapped", "single_reversed", "unaligned"])
def test_history_and_target_follow_logical_rows(windows, layout):
    raw = np.arange(24, dtype=np.float32).reshape(8, 3)
    if layout == "reversed":
        values = raw[:, ::-1]
    elif layout == "swapped":
        values = raw.astype(raw.dtype.newbyteorder("S"))
    elif layout == "single_reversed":
        values = raw[:, :1][:, ::-1]
    else:
        values = np.ndarray(raw.shape, dtype=raw.dtype, buffer=bytearray(128),
                            strides=(13, 4))
        values[:] = raw
    original = values.copy()
    dataset = windows(values, seq_len=3, pred_len=2, stride=2)
    assert len(dataset) == 2
    for i, start in enumerate((0, 2)):
        past, future = dataset[i]
        assert past.dtype == future.dtype == torch.float32
        np.testing.assert_array_equal(past.numpy(), original[start:start + 3])
        np.testing.assert_array_equal(future.numpy(), original[start + 3:start + 5])
    np.testing.assert_array_equal(values, original)


def test_compatible_strides_keep_existing_storage(windows):
    values = np.arange(48, dtype=np.float32).reshape(8, 6)[:, ::2]
    dataset = windows(values, seq_len=3, pred_len=2)
    assert np.shares_memory(dataset.values.numpy(), values)
