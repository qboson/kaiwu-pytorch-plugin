# 基于 GBRBM 自由能的旋转机械振动频谱故障检测

**语言版本**：[中文](README_ZH.md) | [English](README.md)

本示例演示如何基于 `kaiwu-pytorch-plugin` 中的
`GaussianBernoulliRestrictedBoltzmannMachine`（高斯-伯努利受限玻尔兹曼机，GBRBM）
实现**无监督旋转机械故障检测**。训练阶段仅使用**健康工况**的 Welch 对数功率谱
（覆盖低负载、高负载两种连续工况模态），测试阶段直接利用解析**边缘自由能**
$F(v)$ 对轴承外圈故障（含早期微弱与中度两个严重度）进行异常评分。

## 物理背景与能量模型

滚动轴承外圈缺陷在运行过程中会以滚珠通过频率（BPFO）产生准周期、指数衰减的
高频冲击脉冲，激起 2.8–3.6 kHz 附近的结构共振（McFadden & Smith, 1984）；而健康
状态主要由转频及谐波（$1\times$–$4\times$）、随负载变化的结构背景模态以及宽带
测量噪声构成。

GBRBM 将连续高斯可见单元 $v \in \mathbb{R}^{D}$（40 Hz – 5.8 kHz 共 64 个 Welch
对数功率谱频带）与二值伯努利隐单元 $h \in \{0, 1\}^{H}$ 耦合，其哈密顿量为：

$$
E(v, h) = \frac{1}{2} \sum_{i=1}^{D} \frac{(v_i - \mu_i)^2}{\sigma_i^2}
- \sum_{i=1}^{D} \sum_{j=1}^{H} \frac{v_i}{\sigma_i^2} W_{ij} h_j
- \sum_{j=1}^{H} b_j h_j
$$

对二值隐层解析求和边缘化，即可得到精确自由能异常得分（`model.marginal_energy(v)`）：

$$
F(v) = \frac{1}{2} \sum_{i=1}^{D} \frac{(v_i - \mu_i)^2}{\sigma_i^2}
- \sum_{j=1}^{H} \operatorname{softplus}\!\left(\sum_{i=1}^{D} \frac{v_i}{\sigma_i^2} W_{ij} + b_j\right)
$$

健康样本落在低自由能盆地中，而含有共振冲击能量的外圈故障频谱对应显著升高的自由能。

## 零泄漏实验流程

1. **先划分后缩放**：`generate_data.py` 独立合成 `train`（仅 800 条健康样本）、
   `val`（160 健康 + 80 早期故障 + 80 中度故障）与 `test`（250 健康 + 125 早期故障
   + 125 中度故障）三个互不重叠的集合。
2. **仅健康训练集拟合标准化器**：`StandardScaler` 严格只在 `train` 上拟合，原样
   应用于 `val` 与 `test`，杜绝任何分布泄漏。
3. **离线 CD-$k$ 训练**：`train_vibration_gbrbm.py` 调用
   `positive_phase_energy_expectation`、`gibbs_sample` 与 `energy`，配合 Adam +
   余弦退火及 `log_var` 截断完成无监督训练。整个默认流程无需故障标签，也不强依赖
   Kaiwu 真机/云端 license。
4. **验证集锁定阈值**：F1 判定阈值仅在 `val` 上搜索确定，再冻结评估留出 `test` 集。
5. **可选 Kaiwu SA Ising 校验钩子**：添加 `--use-kaiwu-sa` 可验证
   `model.get_ising_matrix()` 导出对称 Ising 矩阵；若在交互式终端中已完成本地 Kaiwu
   SDK license 激活，则会进一步调用 `SimulatedAnnealingOptimizer` 执行
   `model.sample(sampler)`。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `requirements.txt` | 额外依赖（`numpy`、`scipy`、`scikit-learn`、`matplotlib`） |
| `generate_data.py` | 确定性轴承振动信号合成与 Welch 对数功率谱提取 |
| `train_vibration_gbrbm.py` | CLI 训练脚本、PCA 基线对比、`metrics.json` 与 300 DPI 诊断图导出 |
| `gbrbm_vibration_fault.ipynb` | 可直接在 Google Colab 运行的完整交互式教学 Notebook |

## 安装与运行

在仓库根目录安装插件与示例依赖：

```sh
python -m pip install -e .
python -m pip install -r example/gbrbm_vibration_fault/requirements.txt
```

快速冒烟测试（CPU 约 2 秒）：

```sh
python example/gbrbm_vibration_fault/train_vibration_gbrbm.py --quick --output-dir tmp_vibration
```

完整实验（自动检测 `cuda` / `cpu`）：

```sh
python example/gbrbm_vibration_fault/train_vibration_gbrbm.py --epochs 80 --hidden 48 --cd-k 3 --lr 0.005 --output-dir output_vibration
```

最小 API 调用示例：

```python
import torch
from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GaussianBernoulliRestrictedBoltzmannMachine(
    num_visible=64,
    num_hidden=48,
    is_visible_gaussian=True,
    device=device,
)
sample_spectra = torch.randn(16, 64, device=device)
free_energy_scores = model.marginal_energy(sample_spectra)
ising_matrix = model.get_ising_matrix()
```

## 参考结果（CPU，`seed=42`，默认配置）

在严格留出的测试集（250 健康、125 早期故障、125 中度故障）上实测（Python 3.12、
PyTorch 2.13.0+cpu、`kaiwu==1.4.4`、`epochs=80`、`hidden=48`、`cd_k=3`、`lr=0.005`，
CPU 训练耗时约 4.2 秒）：

| 异常得分方法 | ROC-AUC | PR-AUC | F1（val 阈值） | Cohen's $d$ | 早期故障 AUC | 中度故障 AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GBRBM 自由能（`marginal_energy`）** | **0.8265** | 0.8651 | 0.7362 | **1.17** | 0.6617 | **0.9912** |
| **GBRBM 单步重构 MSE** | **0.8433** | **0.8739** | 0.7510 | — | **0.6927** | **0.9939** |
| PCA 重构误差（95% 方差，30 PC） | 0.8239 | 0.8715 | **0.7562** | — | 0.6633 | 0.9844 |

结果解读：
- 在 3 个随机种子（`42, 43, 44`）下，GBRBM 自由能平均 `ROC-AUC = 0.8133`
  （`0.8265 / 0.8204 / 0.7930`，平均 `Cohen's d = 1.16`），而 30 主成分线性 PCA
  基线为 `0.8456`。两者各有所长并如实报告：线性 PCA 在平噪声频带上直接度量正交残差
  能量，而 GBRBM 同时学习了连续概率生成模型，并可将二值隐层直接映射为 Ising 矩阵，
  对接量子/模拟退火采样器。
- 对于**中度外圈故障**，GBRBM 自由能达到 **0.9912 ROC-AUC** 与 **100% 召回率**。
- 运行 `train_vibration_gbrbm.py` 可生成 `metrics.json` 与 300 DPI 的 2×2 出版级
  诊断图（`gbrbm_vibration_fault_summary.png`），包含频谱对比、自由能收敛曲线、
  异常得分分布直方图/KDE 及 ROC 曲线。
