"""Regression tests for RBMRunner.random_state reproducibility."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch


RBM_PATH = Path(__file__).resolve().parents[1] / "example" / "rbm_digits" / "rbm_digits.py"


class _FakeSA:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        type(self).instances.append(self)


class _BaseEstimator:
    pass


class _TransformerMixin:
    pass


class _FakeRBM(torch.nn.Module):
    def __init__(self, num_visible, num_hidden):
        super().__init__()
        self.num_visible = num_visible
        self.num_hidden = num_hidden
        self.quadratic_coef = torch.nn.Parameter(
            torch.randn(num_visible + num_hidden, num_visible + num_hidden)
        )
        self.linear_bias = torch.nn.Parameter(torch.zeros(num_visible + num_hidden))

    def to(self, device):
        return self

    def get_hidden(self, x):
        return torch.cat(
            [x, torch.zeros(x.size(0), self.num_hidden, dtype=x.dtype)], dim=1
        )

    def sample(self, sampler):
        return torch.zeros(
            (2, self.num_visible + self.num_hidden), dtype=torch.float32
        )

    def objective(self, x, s):
        return (x.sum() + s.sum()) * self.linear_bias.sum()


def _gen_even_slices(n, n_packs, n_samples=None):
    total = n if n_samples is None else n_samples
    base, extra = divmod(total, n_packs)
    slices = []
    start = 0
    for index in range(n_packs):
        size = base + (1 if index < extra else 0)
        slices.append(slice(start, start + size))
        start += size
    return slices


def _load_rbm_module():
    fake_modules = {}
    for name in [
        "kaiwu",
        "kaiwu.torch_plugin",
        "kaiwu.torch_plugin._kaiwu_compat",
        "kaiwu.classical",
        "kaiwu.cim",
        "matplotlib",
        "matplotlib.pyplot",
        "seaborn",
        "scipy",
        "scipy.ndimage",
        "sklearn",
        "sklearn.base",
        "sklearn.utils",
        "sklearn.datasets",
        "sklearn.model_selection",
        "sklearn.preprocessing",
        "sklearn.metrics",
    ]:
        module = types.ModuleType(name)
        module.__path__ = []
        fake_modules[name] = module

    fake_modules["kaiwu"].common = SimpleNamespace(
        CheckpointManager=SimpleNamespace(save_dir="")
    )
    fake_modules["kaiwu"].torch_plugin = fake_modules["kaiwu.torch_plugin"]
    fake_modules["kaiwu"].classical = fake_modules["kaiwu.classical"]
    fake_modules["kaiwu"].cim = fake_modules["kaiwu.cim"]
    fake_modules["kaiwu.torch_plugin"].RestrictedBoltzmannMachine = _FakeRBM
    fake_modules["kaiwu.torch_plugin._kaiwu_compat"].PrecisionReducer = MagicMock()
    fake_modules["kaiwu.classical"].SimulatedAnnealingOptimizer = _FakeSA
    fake_modules["kaiwu.cim"].CIMOptimizer = MagicMock()
    fake_modules["sklearn.base"].BaseEstimator = _BaseEstimator
    fake_modules["sklearn.base"].TransformerMixin = _TransformerMixin
    fake_modules["sklearn.utils"].gen_even_slices = _gen_even_slices
    fake_modules["sklearn.datasets"].load_digits = MagicMock()
    fake_modules["sklearn.model_selection"].train_test_split = MagicMock()
    fake_modules["sklearn.preprocessing"].MinMaxScaler = MagicMock()
    fake_modules["sklearn.metrics"].confusion_matrix = MagicMock()
    fake_modules["scipy.ndimage"].shift = MagicMock()

    spec = importlib.util.spec_from_file_location("rbm_digits_under_test", RBM_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fake_modules):
        spec.loader.exec_module(module)
    return module


def test_constructor_passes_random_state_to_sa_sampler():
    _FakeSA.instances.clear()
    module = _load_rbm_module()

    seeded = module.RBMRunner(
        n_components=2, batch_size=2, n_iter=1, random_state=123
    )
    unseeded = module.RBMRunner(
        n_components=2, batch_size=2, n_iter=1, random_state=None
    )

    assert seeded.sampler.kwargs["rand_seed"] == 123
    assert "rand_seed" not in unseeded.sampler.kwargs


def test_fit_is_reproducible_with_random_state():
    module = _load_rbm_module()
    x = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], dtype=torch.float32
    )

    torch.manual_seed(1)
    first = module.RBMRunner(n_components=2, batch_size=2, n_iter=1, random_state=123)
    first.fit(x)

    torch.manual_seed(2)
    second = module.RBMRunner(n_components=2, batch_size=2, n_iter=1, random_state=123)
    second.fit(x)

    assert torch.equal(first.rbm.quadratic_coef, second.rbm.quadratic_coef)
    assert torch.equal(first.rbm.linear_bias, second.rbm.linear_bias)
