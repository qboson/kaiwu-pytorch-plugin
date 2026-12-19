"""Protect forecast inputs and checkpoints from report output path collisions."""

import importlib
from pathlib import Path
import sys

import pytest


@pytest.mark.parametrize("input_arg", ["--checkpoint", "--data-path"])
@pytest.mark.parametrize("hardlink", [False, True])
def test_report_cannot_replace_model_or_observations(input_arg, hardlink, tmp_path, monkeypatch):
    pytest.importorskip("pandas", exc_type=ImportError)
    folder = Path(__file__).resolve().parents[1] / "example/qdeq/simple"
    monkeypatch.syspath_prepend(str(folder))
    name = "simple_forecast_example"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delitem(sys.modules, "etth1_common", raising=False)
    cli = importlib.import_module(name)
    original = tmp_path / "input"
    original.write_bytes(b"preserve")
    report = original
    if hardlink:
        report = tmp_path / "report"
        report.hardlink_to(original)
    monkeypatch.setattr(sys, "argv", [name, input_arg, str(original), "--horizon-metrics", str(report)])
    with pytest.raises(SystemExit) as exit_info:
        cli.parse_args()
    assert exit_info.value.code == 2
    assert original.read_bytes() == b"preserve"
