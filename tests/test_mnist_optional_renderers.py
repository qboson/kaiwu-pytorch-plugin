"""The downstream MLP should not have to install animation and FID packages."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def helpers(monkeypatch):
    for name in ("gif", "imageio", "torchvision", "torchmetrics", "torchmetrics.image.fid"):
        monkeypatch.setitem(sys.modules, name, None)
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/helpers.py"
    spec = importlib.util.spec_from_file_location("mnist_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plain_helpers_do_not_load_animation_or_fid(helpers, tmp_path):
    assert callable(helpers.plot_training_curves)
    history = tmp_path / "history.txt"
    helpers.save_list_to_txt(history, [0.125])
    assert history.read_text().strip() == "0.125000"
    with pytest.raises(ModuleNotFoundError, match="torchmetrics"):
        helpers.FIDCalculator("cpu")
    with pytest.raises(ModuleNotFoundError, match="gif"):
        helpers.gif_output(None, None)


def test_each_frame_renderer_is_decorated_once(helpers, monkeypatch):
    calls = []

    def decorate(fn):
        calls.append(fn.__name__)
        return lambda *args, **kwargs: (args, kwargs)

    monkeypatch.setitem(sys.modules, "gif", SimpleNamespace(frame=decorate))
    for i in range(2):
        assert helpers.gif_output(1, 2, epoch=i) == ((1, 2), {"epoch": i})
    assert helpers.plot_calo_images(3, 4) == ((3, 4), {})
    assert calls == ["gif_output", "plot_calo_images"]
