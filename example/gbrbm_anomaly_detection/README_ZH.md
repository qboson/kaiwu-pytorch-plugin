# 基于 GBRBM 的连续特征异常检测示例

本示例演示如何使用 `kaiwu-torch-plugin` 中的高斯-伯努利受限玻尔兹曼机 `GaussianBernoulliRestrictedBoltzmannMachine`（`gbrbm.py`），对连续实值表格特征进行无监督建模与异常检测。

## 原理与流程

与仅支持离散二值输入的标准 RBM 不同，GBRBM 的可见层为连续高斯单元、隐层为二值伯努利单元，天然适合处理连续数值特征：

1. **单类无监督训练**：使用 `scikit-learn` 内置乳腺癌数据集（30 维连续特征），将良性样本作为正常数据、恶性样本作为异常数据；标准化器仅在正常训练集上拟合，避免数据泄漏。
2. **基于能量的对比散度训练**：通过 `positive_phase_energy_expectation` 与负相能量之差更新参数，支持纯本地 Gibbs 采样（`--sampler gibbs`，默认，无需额外授权）以及 Kaiwu SDK 模拟退火采样器（`--sampler sa`）。
3. **双指标异常打分**：测试阶段同时计算解析边际自由能（`model.marginal_energy(x)`）与连续特征重构均方误差（MSE）。

## 快速运行

使用默认本地 Gibbs 采样器运行（无需下载外部数据或配置授权）：

bash
python example/gbrbm_anomaly_detection/gbrbm_anomaly.py


使用 Kaiwu SDK 模拟退火采样器运行（需先完成 Kaiwu SDK 授权配置）：

bash
python example/gbrbm_anomaly_detection/gbrbm_anomaly.py --sampler sa


### 常用参数说明

- `--hidden`：隐层伯努利单元数（默认：`16`）
- `--epochs`：训练轮数（默认：`40`）
- `--batch-size`：批大小（默认：`32`）
- `--lr`：Adam 学习率（默认：`5e-3`）
- `--sampler`：负相采样后端，支持 `gibbs` 或 `sa`（默认：`gibbs`）
- `--seed`：随机种子（默认：`42`）
- `--no-plot`：不保存可视化结果图

## 参考实验结果

使用默认参数（`--sampler gibbs --epochs 40 --hidden 16 --seed 42`）运行结果如下：

| 异常打分方式 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: |
| 边际自由能（`marginal_energy`） | 0.9640 | 0.9856 |
| 重构均方误差（MSE） | 0.9523 | 0.9809 |

训练阶段重构 MSE 从第 1 轮的 `1.0622` 稳定下降至第 40 轮的 `0.4388`，训练曲线与能量分布图自动保存至 `example/gbrbm_anomaly_detection/outputs/gbrbm_anomaly_results.png`。

## 运行单元测试

bash
python -m pytest tests/test_gbrbm_anomaly_example.py
