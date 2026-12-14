**语言版本**：[中文](README_ZH.md) | [English](README.md)

# UCI Iris 量子变分自编码器（QVAE）表征学习示例

本示例继承 `QVAE` 类，结合多层感知机（MLP）编码器/解码器与 `RestrictedBoltzmannMachine` 潜空间先验，在 `scikit-learn` 内置的 **UCI Iris** 鸢尾花数据集（`sklearn.datasets.load_iris()`）上完成无监督表征学习与特征重建。程序完全在纯 CPU 上约 1 秒内离线跑通，无需下载外部数据，并在同一无泄漏划分上报告重建 MSE、RBM 先验采样统计、下游线性探针分类准确率与 KMeans 聚类指标。

## 概览

- **零核心代码修改**：不修改 `src/kaiwu/torch_plugin/` 下的任何代码，仅调用公开的 `QVAE` 与 `RestrictedBoltzmannMachine` 接口。
- **无数据泄漏预处理**：先对原始样本进行分层 `train` / `val` / `test` 划分，再**仅在训练集**上拟合 `StandardScaler`，随后变换验证集和测试集。
- **双玻尔兹曼采样模式**：
  - `--sampler exact`（默认）：精确向量化 $2^n$ 玻尔兹曼 Ising 采样器（`ExactBoltzmannSampler`，默认 10 个潜自旋即 1,024 个状态，按 $\exp(-E/T)$ 抽取 64 个样本），无需 Kaiwu SDK 授权。
  - `--sampler sa`：调用 Kaiwu 的 `SimulatedAnnealingOptimizer`（需先通过 `python example/license_activate.py` 完成本地 SDK 授权）。
- **下游任务与基线对比**：将 QVAE 重建 MSE 对比经典 2D `PCA`，将无监督潜表征线性探针准确率对比原始特征 `LogisticRegression`，并计算 `KMeans` 调整兰德指数（ARI）和先验采样统计。

## 目录结构

```text
example/qvae_iris/
├── train_iris.py      # 数据加载、IrisQVAE 模型、精确/SA 采样器、基线评估与 CLI
├── requirements.txt   # 额外依赖（scikit-learn）
├── README.md          # 英文文档
└── README_ZH.md       # 中文文档
```

## 数据集与无泄漏划分

`sklearn.datasets.load_iris()` 包含 **150** 个样本、**4** 个连续形态学特征和 **3** 个鸢尾花品种类别（`setosa`、`versicolor`、`virginica`，每类 50 个样本）。

在默认参数 `--test-size 0.2 --val-size 0.25 --split-seed 42` 下：

| 划分 | 样本数 | 用途 |
| --- | ---: | --- |
| `train` | 90 | 拟合 `StandardScaler`，训练 `IrisQVAE`、线性探针及 `PCA(2)` |
| `val` | 30 | 监控验证集重建 MSE、选择最佳轮次并验证线性探针 |
| `test` | 30 | 仅用于最终测试集重建、线性探针与聚类评估 |

## 安装与运行

在仓库根目录安装插件及本示例依赖：

```sh
python -m pip install -e .
python -m pip install -r example/qvae_iris/requirements.txt
```

运行默认的纯 CPU 离线精确采样训练与评估（约 1.2 秒）：

```sh
python example/qvae_iris/train_iris.py
```

将 `checkpoint.pt` 和 `summary.json` 保存到新的输出目录，并加载检查点执行评估：

```sh
python example/qvae_iris/train_iris.py --output-dir runs/qvae-iris
python example/qvae_iris/train_iris.py --evaluate runs/qvae-iris/checkpoint.pt --output-dir runs/qvae-iris-eval
```

调参阶段可使用 `--validation-only` 跳过测试集加载与评估：

```sh
python example/qvae_iris/train_iris.py --validation-only --latent 10 --epochs 150
```

如需切换为 Kaiwu 模拟退火采样器（请先运行 `python example/license_activate.py` 激活本地授权）：

```sh
python example/qvae_iris/train_iris.py --sampler sa --sa-iterations 50
```

## 参考结果（CPU，默认配置）

默认参数：`hidden=32`、`latent=10`、`epochs=150`、`lr=0.02`、`dist_beta=5.0`、`kl_beta=0.01`、`weight_decay=1e-4`、`seed=42`、`split_seed=42`、`--sampler exact`。

| 指标 | 数值 | 说明 |
| --- | ---: | --- |
| 验证集 MSE | 1.0937 → 0.2242 | 最佳轮次 epoch 142 |
| 测试集 MSE | 0.9083 → 0.1634 | 经典 `PCA(2)` 测试集 MSE：`0.0356` |
| 潜表征线性探针准确率（验证 / 测试） | 93.33% / 96.67% | 原始特征 `LogisticRegression` 测试准确率：`93.33%` |
| 测试集潜表征 KMeans ARI | 0.5350 | 无监督三聚类一致性 |
| 测试集平均 RBM 能量 | -5.6509 | 总耗时 `1.68 s`，`solve_calls=151` |
