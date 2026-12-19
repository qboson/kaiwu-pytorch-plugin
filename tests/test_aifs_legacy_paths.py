import importlib

import pytest
import torch

from kaiwu import torch_plugin


@pytest.mark.parametrize("old_root", ["maifs", "optimization.maifs"])
def test_historical_feature_selection_imports(old_root):
    package = "kaiwu.torch_plugin"
    for suffix in ("", ".plugin", ".qubo"):
        old = importlib.import_module(f"{package}.{old_root}{suffix}")
        assert old is importlib.import_module(f"{package}.optimization{suffix}")
    assert torch_plugin.maifs is torch_plugin.optimization.maifs is torch_plugin.aifs


@pytest.mark.parametrize("module,symbol", [
    ("maifs.plugin", "FeatureSelectionWrapper"),
    ("optimization.maifs.qubo", "QuadraticLinearSolver"),
])
def test_historical_class_checkpoint_and_current_names(module, symbol, tmp_path, monkeypatch):
    old_module = "kaiwu.torch_plugin." + module
    cls = getattr(importlib.import_module(old_module), symbol)
    current_name = cls.__module__
    path = tmp_path / "model-class.pt"
    with monkeypatch.context() as patch:
        patch.setattr(cls, "__module__", old_module)
        torch.save(cls, path)
    with torch.serialization.safe_globals([(cls, f"{old_module}.{symbol}")]):
        assert torch.load(path, weights_only=True) is cls
    assert cls.__module__ == current_name
    assert current_name.startswith("kaiwu.torch_plugin.aifs.")


def test_historical_wrapper_restores_pre_aifs_forward_and_update(tmp_path, monkeypatch):
    old_module = "kaiwu.torch_plugin.optimization.maifs.plugin"
    cls = importlib.import_module(old_module).FeatureSelectionWrapper
    model = torch.nn.Linear(2, 1, bias=False)
    wrapper = cls(model, 2, cardinality_k=1)
    inputs = torch.eye(2)
    targets = model(inputs).detach()
    path = tmp_path / "legacy-wrapper.pt"
    for new_field in (
        "cardinality_penalty", "ema_decay", "max_support_changes",
        "_gradient_ema", "_hessian_ema", "replacement",
    ):
        delattr(wrapper, new_field)
    with monkeypatch.context() as patch:
        patch.setattr(cls, "__module__", old_module)
        torch.save(wrapper, path)
    with torch.serialization.safe_globals([(cls, old_module + "." + cls.__name__), torch.nn.Linear]):
        restored = torch.load(path, weights_only=True)
    torch.testing.assert_close(restored(inputs), targets)
    assert restored.update_mask([(inputs, targets)], torch.nn.MSELoss()).sum() == 1
