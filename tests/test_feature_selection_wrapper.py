from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
sys.path.insert(0, src_root)

import kaiwu

kaiwu_src_path = os.path.join(src_root, "kaiwu")
if kaiwu_src_path not in kaiwu.__path__:
    kaiwu.__path__ = [kaiwu_src_path] + list(kaiwu.__path__)

for module_name in list(sys.modules):
    if module_name == "kaiwu.torch_plugin" or module_name.startswith(
        "kaiwu.torch_plugin."
    ):
        del sys.modules[module_name]
if hasattr(kaiwu, "torch_plugin"):
    delattr(kaiwu, "torch_plugin")

from kaiwu.torch_plugin import FeatureSelectionWrapper
from kaiwu.torch_plugin.maifs import plugin


def test_wrapper_applies_mask_before_base_model() -> None:
    """测试特征选择包装器会在基模型前对输入乘以 mask。"""
    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=3,
    )
    with torch.no_grad():
        selector.mask.copy_(torch.tensor([1.0, 0.0, 1.0]))

    x = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
    )

    output = selector(x)

    assert torch.equal(
        output,
        torch.tensor(
            [
                [1.0, 0.0, 3.0],
                [4.0, 0.0, 6.0],
            ]
        ),
    )


def test_fit_weights_updates_mask_with_solver_kwargs(monkeypatch) -> None:
    """测试训练周期到达时会调用 QUBO 求解器并写回新的 mask。"""
    calls: list[dict[str, object]] = []

    def fake_solve_qubo(
        quadratic_matrix: np.ndarray,
        linear_vector: np.ndarray,
        initial_state: np.ndarray,
        solver: str,
        **solver_kwargs: object,
    ) -> np.ndarray:
        calls.append(
            {
                "quadratic_shape": quadratic_matrix.shape,
                "linear_shape": linear_vector.shape,
                "initial_state": initial_state.copy(),
                "solver": solver,
                "solver_kwargs": dict(solver_kwargs),
            }
        )
        return np.array([1, 0, 1, 0])

    monkeypatch.setattr(plugin, "solve_qubo", fake_solve_qubo)

    x = torch.tensor(
        [
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
            [2.0, 0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0, 1.0],
        ]
    )
    y = torch.tensor([[3.0], [-1.0], [3.0], [-1.0]])
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    selector = FeatureSelectionWrapper(
        nn.Linear(4, 1, bias=False),
        feature_dim=4,
        solver="sa",
        solver_kwargs={"alpha": 0.99, "size_limit": 1, "rand_seed": 3},
        mask_update_epochs=1,
    )
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(selector.model.parameters(), lr=0.01)

    mean_loss = selector.fit_weights(loader, loss_fn, optimizer, train_epochs=1)

    assert isinstance(mean_loss, float)
    assert len(calls) == 1
    assert calls[0]["quadratic_shape"] == (4, 4)
    assert calls[0]["linear_shape"] == (4,)
    assert np.array_equal(calls[0]["initial_state"], np.ones(4, dtype=int))
    assert calls[0]["solver"] == "sa"
    assert calls[0]["solver_kwargs"] == {
        "alpha": 0.99,
        "size_limit": 1,
        "rand_seed": 3,
    }
    assert np.array_equal(selector.get_support().astype(int), np.array([1, 0, 1, 0]))
    assert selector.selected_indices().tolist() == [0, 2]
    assert selector.num_selected() == 2


@pytest.mark.parametrize(
    "bounds, expected",
    [
        ({"max_selected_features": 1}, [0, 0, 1]),
        ({"min_selected_features": 2}, [0, 1, 1]),
    ],
)
def test_mask_projection_prefers_the_lowest_loss(monkeypatch, bounds, expected):
    """验证求解器给出的特征掩码超出数量限制时，包装器按最小损失增删特征。

    Args:
        monkeypatch: 临时替换求解器，使其返回越界掩码。
        bounds: 当前用例的特征数量上限或下限。
        expected: 投影后的预期二值掩码。
    """
    weights = [1., 2., 3.]
    model = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([weights]))
    full = "max_selected_features" in bounds
    candidate = np.full(3, int(full))
    # 让求解器返回越界掩码，只隔离求解步骤，保留真实的损失和特征筛选逻辑。
    monkeypatch.setattr(plugin, "solve_qubo", lambda *args, **kwargs: candidate)
    selector = FeatureSelectionWrapper(model, 3, lambda_reg=0., **bounds)
    inputs = torch.eye(3)
    targets = torch.tensor(weights).unsqueeze(1)
    np.testing.assert_array_equal(selector.update_mask([(inputs, targets)], nn.MSELoss()), expected)
    np.testing.assert_array_equal(candidate, np.full(3, int(full)))


def test_diagonal_derivatives_truncate_samples_and_keep_cardinality_penalty():
    """用可手算的平方损失验证样本截取、对角 Hessian 和特征数惩罚。"""
    selector = FeatureSelectionWrapper(nn.Identity(), 2, cardinality_k=1, lambda_reg=0.)
    # 第二条样本刻意放大，若采样上限失效，梯度和二阶导都会明显变化。
    batches = [(torch.tensor([[1., 2.], [9., 9.]]), torch.zeros(2, 2))]
    gradient, hessian = selector.compute_mask_derivatives(
        batches, nn.MSELoss(), hessian_mode="diagonal", max_samples=1,
    )
    np.testing.assert_allclose(gradient, [1., 4.])
    np.testing.assert_allclose(hessian, np.diag([1., 4.]))
    result = selector.update_mask(batches, nn.MSELoss(), hessian_mode="diagonal", max_samples=1)
    np.testing.assert_array_equal(result, [1, 0])


def test_linear_loss_has_zero_mask_hessian():
    """验证线性损失对掩码的梯度为常数，二阶导数为零。"""
    selector = FeatureSelectionWrapper(nn.Identity(), 2)
    inputs = torch.tensor([[1., 2.]])
    gradient, hessian = selector.compute_mask_derivatives(
        [(inputs, torch.zeros_like(inputs))], lambda output, target: (output - target).sum(),
        max_samples=None,
    )
    np.testing.assert_allclose(gradient, [1., 2.])
    np.testing.assert_allclose(hessian, np.zeros((2, 2)))


def test_derivatives_restore_model_state_after_invalid_loss():
    """验证非法损失触发异常后，模型恢复训练模式和参数的梯度开关。"""
    model = nn.Linear(2, 1)
    model.bias.requires_grad_(False)
    selector = FeatureSelectionWrapper(model, 2)
    data = [(torch.ones(1, 2), torch.zeros(1, 1))]
    with pytest.raises(ValueError, match="scalar tensor"):
        selector.compute_mask_derivatives(data, nn.MSELoss(reduction="none"))
    assert selector.training and model.training
    assert model.weight.requires_grad and not model.bias.requires_grad
    with pytest.raises(ValueError, match="no batches"):
        selector.compute_mask_derivatives([], nn.MSELoss())
    with pytest.raises(ValueError, match="hessian_mode"):
        selector.compute_mask_derivatives(data, nn.MSELoss(), hessian_mode="unknown")


@pytest.mark.parametrize("inputs", [torch.tensor(1.), torch.ones(2, 3)])
def test_mask_rejects_missing_or_mismatched_feature_axis(inputs):
    """验证包装器拒绝标量输入和特征维度不匹配的输入。

    Args:
        inputs: 模拟缺少特征维度或特征数不匹配的张量。
    """
    selector = FeatureSelectionWrapper(nn.Identity(), 2)
    with pytest.raises(ValueError, match="dimension|feature axis"):
        selector(inputs)
