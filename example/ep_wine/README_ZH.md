**语言版本**：[中文](README_ZH.md) | [English](README.md)

# UCI Wine 均衡传播分类示例

本示例在 `scikit-learn` 内置的 **UCI Wine** 葡萄酒品种数据集（`sklearn.datasets.load_wine()`）上训练一个紧凑的层状均衡传播网络 `EquilibriumPropagation`（`13-8-3` 自旋结构）。程序完全在纯 CPU 上数秒内离线跑通，无需下载外部数据集，并在同一无泄漏划分上对比经典 `LogisticRegression` 基线。

## 概览

- **零核心代码修改**：不修改 `src/kaiwu/torch_plugin/` 下的任何代码，仅调用公开的 `EquilibriumPropagation` 接口。
- **无数据泄漏预处理**：先对原始样本进行分层 `train` / `val` / `test` 划分，再**仅在训练集**上拟合 `StandardScaler`，随后变换验证集和测试集。
- **双 Ising 求解器模式**：
  - `--sampler exact`（默认）：精确向量化 $2^n$ 自旋枚举器（`8 + 3 = 11` 个自旋，共 2,048 个状态），无需 Kaiwu SDK 授权，纯 CPU 约 4 秒即可完成。
  - `--sampler sa`：调用 Kaiwu 的 `SimulatedAnnealingOptimizer`（需先通过 `python example/license_activate.py` 完成本地 SDK 授权）。
- **最佳轮次保存与离线评估**：按验证集准确率和 Macro-F1 选择最佳模型权重，支持原子写入 `checkpoint.pt` 与 `summary.json`，并支持通过 `--evaluate` 恢复评估。

## 目录结构

```text
example/ep_wine/
├── train_wine.py      # 数据加载、EP 训练、精确/SA 求解器、LogReg 基线与 CLI
├── requirements.txt   # 额外依赖（scikit-learn）
├── README.md          # 英文文档
└── README_ZH.md       # 中文文档
```

## 数据集与无泄漏划分

`sklearn.datasets.load_wine()` 包含 **178** 个样本、**13** 个连续化学特征和 **3** 个葡萄酒品种类别（`class_0`: 59、`class_1`: 71、`class_2`: 48）。

在默认参数 `--test-size 0.2 --val-size 0.2 --split-seed 42` 下：

| 划分 | 样本数 | 用途 |
| --- | ---: | --- |
| `train` | 113 | 拟合 `StandardScaler`，训练 EP 与 `LogisticRegression` |
| `val` | 29 | 监控每轮验证集准确率与 Macro-F1 并选择最佳轮次 |
| `test` | 36 | 仅用于最终测试评估 |

## 安装与运行

在仓库根目录安装插件及本示例依赖：

```sh
python -m pip install -e .
python -m pip install -r example/ep_wine/requirements.txt
```

运行默认的纯 CPU 离线精确求解训练与评估（约 4 秒）：

```sh
python example/ep_wine/train_wine.py
```

将 `checkpoint.pt` 和 `summary.json` 保存到新的输出目录，并加载检查点执行评估：

```sh
python example/ep_wine/train_wine.py --output-dir runs/ep-wine
python example/ep_wine/train_wine.py --evaluate runs/ep-wine/checkpoint.pt --output-dir runs/ep-wine-eval
```

调参阶段可使用 `--validation-only` 跳过测试集加载与评估：

```sh
python example/ep_wine/train_wine.py --validation-only --hidden 8 --epochs 20
```

如需切换为 Kaiwu 模拟退火求解器（请先运行 `python example/license_activate.py` 激活本地授权）：

```sh
python example/ep_wine/train_wine.py --sampler sa --sa-iterations 50
```

## 参考结果（CPU，默认配置）

默认参数：`hidden=8`、`epochs=20`、`batch_size=16`、`lr=0.05`、`beta=1.5`、`weight_decay=1e-3`、`seed=42`、`split_seed=42`、`--sampler exact`。

| 模型 | 验证集准确率 | 测试集准确率 | 测试集 Macro-F1 | 耗时 |
| --- | ---: | ---: | ---: | ---: |
| Equilibrium Propagation (`13-8-3`, exact) | 96.55% | 94.44% | 0.9453 | 3.85 s |
| `LogisticRegression` 基线 | 100.00% | 97.22% | — | < 0.1 s |

> **注意**：EP 的关联差目标函数 `(E_nudged - E_free) / beta` 可能出现负值，不能与交叉熵损失直接进行数值对比。
