"""Configuration output accepts paths and retains existing files on encode errors."""

import json
from pathlib import Path
import runpy

import pytest


def test_run_config_writes_nested_sampler_paths(tmp_path):
    module = Path(__file__).resolve().parents[1] / "example/qdiffusion/dplm/utils/io.py"
    save_json = runpy.run_path(str(module))["save_json"]
    path = tmp_path / "output/run_config.json"
    payload = {"sampler": {"sampler_kwargs": {"tmp_dir": tmp_path / "cim", "reads": 4}}}

    save_json(path, payload)

    assert json.loads(path.read_text()) == {
        "sampler": {"sampler_kwargs": {"tmp_dir": str(tmp_path / "cim"), "reads": 4}}
    }
    assert isinstance(payload["sampler"]["sampler_kwargs"]["tmp_dir"], Path)
    with pytest.raises(TypeError, match="not JSON serializable"):
        save_json(path, {"unsupported": object()})
    assert json.loads(path.read_text())["sampler"]["sampler_kwargs"]["reads"] == 4
