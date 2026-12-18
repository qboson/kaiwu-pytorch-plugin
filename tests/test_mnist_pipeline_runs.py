"""Each default pipeline owns a directory, even with a shared config."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def factory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/downstream/pipeline.py"
    monkeypatch.setitem(sys.modules, "model", Mock())
    monkeypatch.setitem(sys.modules, "trainer", Mock())
    monkeypatch.setitem(sys.modules, "downstream", SimpleNamespace(MLPClassifier=SimpleNamespace))
    spec = importlib.util.spec_from_file_location("pipeline_runs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clock = Mock()
    clock.now.return_value.strftime.return_value = "20251001_121212"
    monkeypatch.setattr(module, "datetime", clock)
    return module.get_full_pipeline


def location(pipeline):
    directory = pipeline.named_steps["qvae"].config.output_dir
    assert pipeline.named_steps["classifier"].save_path == directory
    return Path(directory)


def test_automatic_paths_do_not_collide(factory):
    config = SimpleNamespace(output_dir=None)
    first = location(factory(config))
    second = location(factory(config))
    third = location(factory(SimpleNamespace(output_dir=None)))
    assert len({first, second, third}) == 3
    assert config.output_dir is None
    for i, path in enumerate([first, second, third]):
        (path / "results.json").write_text(str(i))
    assert (first / "results.json").read_text() == "0"


def test_explicit_path_is_still_shared(factory, tmp_path):
    config = SimpleNamespace(output_dir=tmp_path)
    assert location(factory(config)) == location(factory(config)) == tmp_path
