"""Verify that the two ETTh1 entry points forward explicit window settings."""

import importlib.util
from pathlib import Path
import sys

import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "example/qdeq/simple"


@pytest.mark.parametrize(("script", "options", "expected"), [
    ("simple_train_example", ["--train-stride", "3", "--eval-stride", "11", "--batch-size", "5"],
     {"train_stride": 3, "eval_stride": 11, "batch_size": 5}),
    ("simple_forecast_example", ["--eval-stride", "9", "--batch-size", "4"],
     {"eval_stride": 9, "batch_size": 4}),
    ("simple_train_example", [], {}),
])
def test_entrypoint_forwards_loader_options(monkeypatch, tmp_path, script, options, expected):
    pytest.importorskip("pandas", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location(f"stride_{script}", EXAMPLE / f"{script}.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    import torch
    checkpoint = tmp_path / "stride.pt"
    torch.save({"state_dict": {}}, checkpoint)
    monkeypatch.setattr(sys, "argv", [script, "--checkpoint", str(checkpoint), *options])

    class LoaderReached(Exception):
        pass

    def capture(path, **kwargs):
        assert path == entry.DEFAULT_DATA_PATH
        assert kwargs == expected
        raise LoaderReached

    monkeypatch.setattr(entry, "build_loaders", capture)
    with pytest.raises(LoaderReached):
        entry.main()

    monkeypatch.setattr(sys, "argv", [script, "--eval-stride", "0"])
    with pytest.raises(SystemExit):
        entry.parse_args()
