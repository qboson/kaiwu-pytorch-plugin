"""DBN parameter export must support bfloat16 tensors."""

import os
import subprocess
import sys


def test_bfloat16_parameters_are_widened_before_numpy_export():
    """The export path should widen only bfloat16 tensors before NumPy conversion."""
    script = r'''
import sys
import types

import torch

root = sys.argv[1]
sys.path.insert(0, root + "/example/dbn_digits")

def install_module(name, **attributes):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module

class FakeTensor:
    def __init__(self, dtype, marker):
        self.dtype = dtype
        self.marker = marker

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        assert self.dtype == torch.bfloat16
        return FakeTensor(torch.float32, self.marker + ":float")

    def __getitem__(self, _):
        return self

    def numpy(self):
        return self.marker

class BaseEstimator:
    pass

class ClassifierMixin:
    pass

install_module("dbn_trainer", DBNPretrainer=object)
install_module("scipy", ndimage=install_module("scipy.ndimage", shift=object()))
install_module("matplotlib", pyplot=install_module("matplotlib.pyplot"))
install_module("seaborn")
install_module("sklearn")
install_module("sklearn.datasets", load_digits=object())
install_module("sklearn.base", BaseEstimator=BaseEstimator, ClassifierMixin=ClassifierMixin)
install_module("sklearn.model_selection", train_test_split=object())
install_module("sklearn.preprocessing", MinMaxScaler=object, LabelEncoder=object)
install_module("sklearn.metrics", confusion_matrix=object())
install_module("sklearn.utils", validation=install_module(
    "sklearn.utils.validation",
    check_X_y=object(),
    check_array=object(),
    check_is_fitted=object(),
))

import supervised_dbn_digits as module

saved = []
module.np.save = lambda path, value: saved.append((path, value))

class ConcreteDBN(module.AbstractSupervisedDBN):
    def _fine_tuning(self, *args, **kwargs):
        pass

    def _predict_proba_classifier(self, *args, **kwargs):
        pass

    def _predict_proba_fine_tuning(self, *args, **kwargs):
        pass

    def _predict_with_classifier(self, *args, **kwargs):
        pass

    def _predict_with_fine_tuning(self, *args, **kwargs):
        pass

    def _train_classifier(self, *args, **kwargs):
        pass

model = object.__new__(ConcreteDBN)
model.unsupervised_dbn = types.SimpleNamespace(
    _n_layers=1,
    get_rbm_layer=lambda _: types.SimpleNamespace(
        quadratic_coef=FakeTensor(torch.bfloat16, "weights"),
        linear_bias=FakeTensor(torch.bfloat16, "bias"),
        num_visible=1,
    ),
)
model.fine_tuning = False
model.save_parameters("bf16")

assert saved == [
    ("data/bf16_pretrain_layer0_weights.npy", "weights:float"),
    ("data/bf16_pretrain_layer0_bias.npy", "bias:float"),
]
assert module._parameter_to_numpy(FakeTensor(torch.float16, "fp16")) == "fp16"
assert module._parameter_to_numpy(FakeTensor(torch.float64, "fp64")) == "fp64"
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
