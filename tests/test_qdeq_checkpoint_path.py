"""The ETTh1 training CLI must never save over its input data."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def parse_args(monkeypatch):
    """Exercise the training parser without importing example-only SDK helpers."""
    script = Path(__file__).resolve().parents[1] / "example/qdeq/simple/simple_train_example.py"
    helpers = SimpleNamespace(
        DEFAULT_CHECKPOINT=Path("model.pt"),
        DEFAULT_DATA_PATH=Path("ETTh1.csv"),
        DEQForecaster=None,
        build_config=None,
        build_loaders=None,
        build_sampler=None,
        evaluate=None,
    )
    monkeypatch.setitem(sys.modules, "etth1_common", helpers)
    parse = runpy.run_path(str(script))["parse_args"]

    def parse_paths(data, checkpoint):
        argv = ["train", "--data-path", str(data), "--checkpoint", str(checkpoint)]
        monkeypatch.setattr(sys, "argv", argv)
        return parse()

    return parse_paths


@pytest.mark.parametrize("alias", ["same", "relative", "hardlink"])
def test_reject_checkpoint_alias(parse_args, tmp_path, monkeypatch, capsys, alias):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "ETTh1.csv"
    data.write_text("date,OT\n2016-07-01,10\n", encoding="utf-8")
    checkpoint = data
    if alias == "relative":
        checkpoint = Path(data.name)
    elif alias == "hardlink":
        checkpoint = tmp_path / "model.pt"
        try:
            checkpoint.hardlink_to(data)
        except OSError:
            pytest.skip("This filesystem does not support hard links")
    with pytest.raises(SystemExit) as caught:
        parse_args(data, checkpoint)
    assert caught.value.code == 2
    assert "--checkpoint must not refer to the same file as --data-path" in capsys.readouterr().err


@pytest.mark.parametrize("existing", [True, False])
def test_allow_distinct_checkpoint(parse_args, tmp_path, existing):
    data = tmp_path / "ETTh1.csv"
    data.touch()
    checkpoint = tmp_path / "model.pt"
    if existing:
        checkpoint.touch()
    assert parse_args(data, checkpoint).checkpoint == checkpoint
