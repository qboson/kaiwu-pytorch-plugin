"""The four augmentations should be exact integer shifts of whole image batches."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture(params=["rbm", "dbn"])
def digits(request, monkeypatch):
    pytest.importorskip("seaborn")
    base = Path(__file__).resolve().parents[1] / "example"
    rbm = request.param == "rbm"
    path = base / ("rbm_digits/rbm_digits.py" if rbm else "dbn_digits/supervised_dbn_digits.py")
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("digits_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    owner = module.RBMRunner.__new__(module.RBMRunner) if rbm else module
    return module, owner


def test_single_image_has_no_interpolation_artifacts(digits):
    _, owner = digits
    image = np.zeros((8, 8))
    image[2, 3] = 16
    expected = np.zeros_like(image)
    expected[1, 3] = 16
    np.testing.assert_array_equal(owner.translate_image(image, "up"), expected)
    assert image[2, 3] == 16


def test_loader_translates_each_batch_four_times(digits, monkeypatch):
    module, owner = digits
    images = np.arange(20 * 64).reshape(20, 8, 8)
    monkeypatch.setattr(module, "load_digits",
                        lambda: SimpleNamespace(images=images, target=np.arange(len(images))))
    translate = Mock(wraps=owner.translate_image)
    monkeypatch.setattr(owner, "translate_image", translate)
    x, test, y, _ = owner.load_data()
    assert [c.args[0].shape for c in translate.call_args_list] == [(16, 8, 8)] * 4
    assert x.shape == (80, 64) and test.shape == (4, 64)
    np.testing.assert_array_equal(y, np.repeat(y[::5], 5))
