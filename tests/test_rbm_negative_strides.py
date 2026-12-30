"""RBMRunner should accept NumPy views with negative strides."""

import os
import subprocess
import importlib.util
import sys


def test_rbm_transform_makes_negative_stride_views_contiguous():
    """Transform should preserve logical order while satisfying torch's stride contract."""
    script = r'''
import importlib.util
import sys
import types

import numpy as np

root = sys.argv[1]

def install_module(name, **attributes):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module

class Context:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

class FakeTensor:
    def __init__(self, values):
        self.values = values

    def to(self, _):
        return self

    def __getitem__(self, _):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values

class FakeRBM:
    num_visible = 2

    def to(self, _):
        return self

    def parameters(self):
        return []

    def get_hidden(self, values):
        return FakeTensor(np.concatenate([values.values, values.values], axis=1))

class BaseEstimator:
    pass

class TransformerMixin:
    pass

captured = []
torch = install_module(
    "torch",
    FloatTensor=lambda values: (captured.append(values) or FakeTensor(values)),
    no_grad=lambda: Context(),
    device=lambda name: name,
    cuda=types.SimpleNamespace(is_available=lambda: False),
)
install_module("torch.optim", SGD=object)
install_module("scipy", ndimage=install_module("scipy.ndimage", shift=object()))
install_module("matplotlib", pyplot=install_module("matplotlib.pyplot"))
install_module("seaborn")
install_module("sklearn", __path__=[])
install_module("sklearn.base", BaseEstimator=BaseEstimator, TransformerMixin=TransformerMixin)
install_module("sklearn.utils", gen_even_slices=object())
install_module("sklearn.datasets", load_digits=object())
install_module("sklearn.model_selection", train_test_split=object())
install_module("sklearn.preprocessing", MinMaxScaler=object)
install_module("sklearn.metrics", confusion_matrix=object())
install_module("kaiwu")
install_module("kaiwu.classical", SimulatedAnnealingOptimizer=object)
install_module("kaiwu.cim", CIMOptimizer=object)
install_module("kaiwu.torch_plugin", RestrictedBoltzmannMachine=object)
install_module("kaiwu.torch_plugin._kaiwu_compat", PrecisionReducer=object)

spec = importlib.util.spec_from_file_location(
    "rbm_digits_module", root + "/example/rbm_digits/rbm_digits.py"
)
rbm_digits = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rbm_digits)

rbm_digits.RestrictedBoltzmannMachine = lambda *_: FakeRBM()
rbm_digits.SGD = lambda *_args, **_kwargs: object()
rbm_digits.gen_even_slices = lambda *_args, **_kwargs: []

runner = object.__new__(rbm_digits.RBMRunner)
runner.rbm = FakeRBM()
runner.device = "cpu"
runner.n_components = 2
runner.learning_rate = 0.1
runner.batch_size = 2
runner.n_iter = 0
source = np.arange(15, dtype=np.float32).reshape(5, 3)
view = source[:, ::-1]
actual = runner.transform(view)

assert captured[0].flags.c_contiguous
np.testing.assert_array_equal(captured[0], view)
np.testing.assert_array_equal(actual, np.concatenate([view, view], axis=1))
runner.fit(view)
assert captured[1].flags.c_contiguous
np.testing.assert_array_equal(captured[1], view)
'''
    root = os.path.dirname(os.path.dirname(__file__))
    result = subprocess.run(
        [sys.executable, "-c", script, root],
        cwd=root,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
