"""The ETTh1 example validates external observations before creating windows."""

from pathlib import Path
import runpy

import pytest
from torch import nn


@pytest.fixture
def helpers(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    functions = runpy.run_path(str(path))
    globals_map = functions["build_loaders"].__globals__
    for name, size in (("TRAIN_ROWS", 4), ("VAL_ROWS", 3), ("TEST_ROWS", 3)):
        monkeypatch.setitem(globals_map, name, size)
    return functions


def write_csv(path, values):
    rows = ["date,OT"] + [f"{index},{value}" for index, value in enumerate(values)]
    path.write_text("\n".join(rows), encoding="utf-8")


def test_external_csv_requires_complete_splits(helpers, tmp_path):
    path = tmp_path / "ETTh1.csv"
    write_csv(path, range(9))
    with pytest.raises(ValueError, match="requires at least 10 rows"):
        helpers["build_loaders"](path, seq_len=2, pred_len=1)


@pytest.mark.parametrize("invalid", ["", "NaN", "inf"])
def test_external_csv_rejects_nonfinite_observations(helpers, tmp_path, invalid):
    path = tmp_path / "ETTh1.csv"
    write_csv(path, [0, 1, 2, 3, 4, 5, 6, 7, invalid, 9])
    with pytest.raises(ValueError, match="finite observations"):
        helpers["build_loaders"](path, seq_len=2, pred_len=1)


def test_valid_csv_retains_forecast_boundaries_and_training_scaling(helpers, tmp_path):
    path = tmp_path / "ETTh1.csv"
    write_csv(path, range(10))
    loaders = helpers["build_loaders"](path, seq_len=2, pred_len=1, eval_stride=1)
    std = (1.25 ** 0.5)
    assert len(loaders["val"].dataset) == len(loaders["test"].dataset) == 3
    assert loaders["val"].dataset[0][1].item() == pytest.approx((4 - 1.5) / std)
    assert loaders["test"].dataset[0][1].item() == pytest.approx((7 - 1.5) / std)


def test_empty_evaluation_has_an_explicit_error(helpers):
    with pytest.raises(ValueError, match="non-empty loader"):
        helpers["evaluate"](nn.Identity(), [])
