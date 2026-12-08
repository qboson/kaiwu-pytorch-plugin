**语言版本**：[中文](README_ZH.md) | [English](README.md)

# 基于 MAIFS 的临床糖尿病进展回归特征选择示例

本示例在 `scikit-learn` 内置的真实临床 **Diabetes** 糖尿病进展回归数据集（`sklearn.datasets.load_diabetes()`）上演示 `kaiwu.torch_plugin.FeatureSelectionWrapper`（MAIFS）。程序在纯 CPU 上数秒内完全离线跑通，无需下载外部数据，也无需 Kaiwu SDK 授权；在同一无数据泄漏划分上对比全特征线性回归基线与基数约束 QUBO 特征选择模型。

## 概览

- **零核心代码修改**：不修改 `src/kaiwu/torch_plugin/` 下的任何代码，仅调用公开的 `FeatureSelectionWrapper` 接口。
- **严格无数据泄漏预处理**：先对原始患者样本进行固定随机种子的 `train` / `val` / `test` 划分，再**仅在训练集**上拟合 `StandardScaler` 与目标值均值/标准差；评估时将预测值反归一化回原始临床指标量纲，计算 MSE 与 $R^2$。
- **QUBO 驱动的硬掩码特征选择**：训练过程中 `FeatureSelectionWrapper` 计算损失关于特征掩码的精确一阶梯度与二阶 Hessian，构造基数约束 QUBO 问题，并默认调用内置离线 `local_search` 求解器（`--solver local_search`）；也支持通过 `--solver sa` 切换至 Kaiwu 模拟退火（需先通过 `python example/license_activate.py` 完成本地授权）。
- **临床可解释性**：在默认 `--cardinality-k 3` 下，MAIFS 选出 `['bmi', 'bp', 's5']`（体质指数、平均血压与血清甘油三酯对数值），剔除 70% 特征的同时在独立测试集上获得比 10 特征全量基线更低的 MSE 和更高的 $R^2$。

## 目录结构

```text
example/maifs_diabetes/
├── train_diabetes.py  # 无泄漏数据加载、全特征基线、MAIFS 特征选择与 CLI
├── requirements.txt   # 额外依赖（scikit-learn）
├── README.md          # 英文文档
└── README_ZH.md       # 中文文档
```

## 数据集与无泄漏划分

`sklearn.datasets.load_diabetes()` 包含 **442** 名糖尿病患者的 **10** 项生理基线特征（`age`、`sex`、`bmi`、`bp`、`s1`、`s2`、`s3`、`s4`、`s5`、`s6`），回归目标为一年后疾病进展的定量指标。

在默认参数 `--test-size 0.2 --val-size 0.2 --split-seed 42` 下：

| 划分 | 样本数 | 用途 |
| --- | ---: | --- |
| `train` | 282 | 拟合 `StandardScaler` 与目标归一化统计量，训练全特征基线与 MAIFS 模型 |
| `val` | 71 | 验证集 MSE 与 $R^2$ 监控 |
| `test` | 89 | 仅用于最终独立测试评估 |

## 安装与运行

在仓库根目录安装插件及本示例依赖：

```sh
python -m pip install -e .
python -m pip install -r example/maifs_diabetes/requirements.txt
```

运行默认的纯 CPU 离线示例（`--cardinality-k 3`、`--solver local_search`）：

```sh
python example/maifs_diabetes/train_diabetes.py
```

选择 top-4 临床特征并将完整评估结果写入 JSON 报告：

```sh
python example/maifs_diabetes/train_diabetes.py --cardinality-k 4 --output-json runs/maifs_diabetes_k4.json
```

如需切换为 Kaiwu 模拟退火求解器（请先运行 `python example/license_activate.py` 激活本地授权）：

```sh
python example/maifs_diabetes/train_diabetes.py --solver sa --cardinality-k 3
```

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--cardinality-k` | `3` | 目标选出的临床特征数量（`1 <= k <= 10`） |
| `--epochs` | `100` | 含周期性 QUBO 掩码更新的权重训练轮数 |
| `--mask-update-epochs` | `25` | `FeatureSelectionWrapper` 掩码更新间隔轮数 |
| `--finetune-epochs` | `20` | 掩码固定后的权重微调轮数 |
| `--batch-size` | `32` | Adam 优化器的批大小 |
| `--lr` | `0.05` | Adam 学习率 |
| `--lambda-reg` | `0.0` | QUBO 中每个选中特征的线性稀疏惩罚系数 |
| `--solver` | `local_search` | QUBO 求解器（默认离线 `local_search`，可选 `sa`） |
| `--solver-max-iter` | `1000` | 传给 QUBO 求解器的最大迭代次数 |
| `--test-size` | `0.2` | 测试集划分比例，范围 `(0, 0.5)` |
| `--val-size` | `0.2` | 验证集占 train+val 的比例，范围 `(0, 0.5)` |
| `--split-seed` | `42` | 固定数据集划分的随机种子 |
| `--seed` | `42` | 固定 PyTorch 参数初始化的随机种子 |
| `--output-json` | `None` | 可选路径，原子写入完整 JSON 汇总报告 |

## 参考结果（CPU，默认配置）

默认配置：`epochs=100`、`mask_update_epochs=25`、`finetune_epochs=20`、`batch_size=32`、`lr=0.05`、`solver=local_search`、`split_seed=42`、`seed=42`。指标均在 Diabetes 原始临床目标量纲下计算。

| 模型 | 特征数 | 选出的临床特征 | 验证集 MSE | 验证集 $R^2$ | 测试集 MSE | 测试集 $R^2$ |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 全特征线性基线 | 10 / 10 | 全部 10 个特征 | 2839.89 | 0.4718 | 2915.14 | 0.4498 |
| MAIFS (`--cardinality-k 3`) | 3 / 10 | `bmi`, `bp`, `s5` | 2941.96 | 0.4528 | 2866.69 | 0.4589 |
| MAIFS (`--cardinality-k 4`) | 4 / 10 | `sex`, `bmi`, `bp`, `s5` | 2985.38 | 0.4447 | 2796.37 | 0.4722 |
