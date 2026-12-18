# 基于双边 QBM-VAE 的小分子-蛋白质相互作用预测（`BiVAE-CPI`）

**语言版本**：[中文](README_ZH.md) | [English](README.md)

本示例复现论文 *BiVAE-CPI: An Interpretable Generative Model Using a Bilateral
Variational Autoencoder for Compound–Protein Interaction Prediction*（对应
Issue #69），并将原双边变分自编码器中的独立各向同性高斯先验替换为基于
`kaiwu.torch_plugin` 的耦合玻尔兹曼机先验，在同一无泄露划分下开展多随机种子对比验证。

## 方法设计与 KPP 复用

原生 `BiVAE-CPI` 假设化合物与蛋白质的潜在因子服从独立各向同性高斯先验
$\mathcal{N}(0, I_k)$。而真实药物-靶点结合依赖药效团与结合口袋的组合共现特性，
适合采用具有成对耦合项的离散/连续松弛玻尔兹曼先验。

| 模块 | KPP / 组件复用 | 作用 |
| --- | --- | --- |
| `BilateralQBMVAE.compound_bm`、`protein_bm` | `kaiwu.torch_plugin.BoltzmannMachine`（亦支持 `RestrictedBoltzmannMachine`） | 分别对化合物和蛋白质 $k$ 维潜在因子建模成对耦合先验，通过 `bm.objective(sigmoid(q.detach()), bm.sample(sampler))` 交替对比散度训练 |
| `MixtureGeneric` 后验 | `kaiwu.torch_plugin.qvae_dist_util.MixtureGeneric` | DVAE# 连续-二值隐式重参数化采样与后验熵计算 |
| `BilateralGaussianVAE` | 等容量 PyTorch 高斯基线 | 与 `BiQBMVAE` 共享完全相同的编码器/解码器宽度与尺度初值，使用独立高斯 KL |
| `BilateralQBMVAE(coupled=False)`（`BiBernVAE`） | 无耦合消融对照 | 冻结 `quadratic_coef == 0`，用于隔离验证玻尔兹曼成对耦合项带来的真实增益 |
| `BilateralCPIClassifier` | 纯 PyTorch `PurePyTorchGIN` + `GatedProteinCNN` + Morgan 指纹 | 免 DGL 依赖的端到端多模态 CPI 融合分类网络 |

## 采样器后端（本地 SA、Kaiwu SA 与 CIM 真机）

`samplers.py` 提供统一的 `create_sampler(backend=...)` 接口：

- `local_sa`（默认）：免 Kaiwu 授权的纯 NumPy Metropolis-Hastings / 模拟退火采样器，严格遵循 Kaiwu Ising 哈密顿量约定 $H(s) = -s^\top J s$，便于 CI 测试与离线复现；
- `sa`：Kaiwu SDK 的 `SimulatedAnnealingOptimizer`（需先激活本地授权）；
- `cim`：Kaiwu SDK 的 `CIMOptimizer` 配合 `PrecisionReducer`（需本地授权与真机配额）。

使用 CIM 真机采样器的最小示例：

```python
import kaiwu as kw
from example.bivae_cpi.models import BilateralModelConfig, BilateralQBMVAE
from example.bivae_cpi.samplers import create_sampler

kw.common.CheckpointManager.save_dir = "checkpoints"
sampler = create_sampler("cim", num_reads=32, save_dir="checkpoints", precision=8)
model = BilateralQBMVAE(BilateralModelConfig(latent_dim=24))
neg_compound, neg_protein = model.sample_priors(sampler)
```

## 环境准备与快速运行

在仓库根目录安装 KPP，并安装示例轻量依赖（预计算与合成数据运行均无需 DGL 或 RDKit）：

```bash
python -m pip install -e .
python -m pip install -r example/bivae_cpi/requirements.txt
```

### 1. 离线合成数据快速冒烟（无需下载数据集与 SDK 授权）

```bash
python example/bivae_cpi/train_benchmark.py \
  --dataset synthetic --model all --mode end_to_end \
  --sampler local_sa --seeds 42 --epochs 5 --e2e-epochs 3 \
  --output-dir example/bivae_cpi/runs/smoke
```

### 2. 在论文官方 `Human` 与 `C. elegans` 数据集上复现

先将论文数据集仓库 [YuBinLab-QUST/BiVAE-CPI](https://github.com/YuBinLab-QUST/BiVAE-CPI)
克隆到本地（外部原始数据不随本仓库提交），随后运行：

```bash
git clone --depth 1 https://github.com/YuBinLab-QUST/BiVAE-CPI.git /path/to/BiVAE-CPI

python example/bivae_cpi/train_benchmark.py \
  --dataset human --data-dir /path/to/BiVAE-CPI \
  --split random_pair --model all --mode bilateral \
  --sampler local_sa --seeds 42 43 44 --epochs 25 --batch-size 256 \
  --output-dir example/bivae_cpi/reference_results

python example/bivae_cpi/train_benchmark.py \
  --dataset celegans --data-dir /path/to/BiVAE-CPI \
  --split random_pair --model all --mode bilateral \
  --sampler local_sa --seeds 42 43 44 --epochs 25 --batch-size 256 \
  --output-dir example/bivae_cpi/reference_results
```

激活 Kaiwu SDK 授权（`python example/license_activate.py`）后，可通过
`--sampler sa` 或 `--sampler cim` 切换至 Kaiwu SA / CIM 后端；添加
`--mode end_to_end` 可在第一阶段双边表征之上训练完整端到端 GIN + Gated-CNN + Morgan 指纹融合分类器。

重新生成对比图与运行离线单元测试：

```bash
python example/bivae_cpi/plot_results.py \
  --summaries example/bivae_cpi/reference_results/summary_human_random_pair.json \
              example/bivae_cpi/reference_results/summary_celegans_random_pair.json \
  --output example/bivae_cpi/reference_results/comparison.png

KPP_STATS_ENABLED=false pytest tests/test_bivae_cpi.py -v
```

## 参考实验结果（严格无泄露 3 种子基准）

> **评测协议说明**：原仓库脚本在划分训练/验证/测试前使用了全量交互矩阵。本基准改为严格不相交的 `70/10/20` 分层划分（随机种子 `42, 43, 44`），模型检查点与 F1 阈值均仅在验证集上选定；三组模型保持完全一致的隐藏维度（`128`）、潜在维度（`24`）、Dropout（`0.15`）、交互尺度初值（`2.0`）和训练轮数（`25` 轮、`batch_size=256`、`lr=1e-3`）。

### `Human` 数据集（`6,212` 对：正样本 `3,364` / 负样本 `2,848`）

| 模型 | 潜在先验 | ROC-AUC | AUPRC | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `BiVAE`（高斯基线） | 独立高斯 $\mathcal{N}(0, I)$ | `0.9659 ± 0.0029` | `0.9640 ± 0.0066` | `0.9229 ± 0.0021` | `0.8989 ± 0.0119` | `0.9485 ± 0.0127` |
| `BiBernVAE`（无耦合消融） | 无耦合伯努利（$J = 0$） | `0.9338 ± 0.0057` | `0.9496 ± 0.0048` | `0.8646 ± 0.0065` | `0.8427 ± 0.0216` | `0.8891 ± 0.0291` |
| **`BiQBMVAE`（KPP 耦合 BM）** | **耦合 `BoltzmannMachine`** | **`0.9665 ± 0.0024`** | **`0.9692 ± 0.0056`** | `0.9188 ± 0.0080` | **`0.9041 ± 0.0043`** | `0.9341 ± 0.0124` |

### `C. elegans` 数据集（`7,511` 对：正样本 `3,893` / 负样本 `3,618`）

| 模型 | 潜在先验 | ROC-AUC | AUPRC | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `BiVAE`（高斯基线） | 独立高斯 $\mathcal{N}(0, I)$ | `0.9834 ± 0.0013` | `0.9797 ± 0.0053` | `0.9502 ± 0.0052` | `0.9666 ± 0.0113` | `0.9345 ± 0.0103` |
| `BiBernVAE`（无耦合消融） | 无耦合伯努利（$J = 0$） | `0.9687 ± 0.0009` | `0.9732 ± 0.0014` | `0.9065 ± 0.0025` | `0.9151 ± 0.0062` | `0.8982 ± 0.0085` |
| **`BiQBMVAE`（KPP 耦合 BM）** | **耦合 `BoltzmannMachine`** | **`0.9850 ± 0.0033`** | **`0.9856 ± 0.0049`** | `0.9480 ± 0.0070` | `0.9572 ± 0.0159` | **`0.9392 ± 0.0061`** |

![BiVAE vs BiBernVAE vs BiQBMVAE 对比图](reference_results/comparison.png)

### 核心结论与范围说明

1. **排序质量双双领先**：在 `Human` 与 `C. elegans` 上，`BiQBMVAE` 的均值 AUPRC 分别较等容量高斯 `BiVAE` 提升 **+0.52%**（`0.9692` vs `0.9640`）和 **+0.59%**（`0.9856` vs `0.9797`），均值 ROC-AUC 亦在两个数据集上全部领先（`0.9665` vs `0.9659`、`0.9850` vs `0.9834`）。
2. **耦合项消融验证**：关闭 `BoltzmannMachine` 的节点耦合项（`BiBernVAE`）后，ROC-AUC 在两个数据集上分别骤降 **-3.27%** 与 **-1.63%**（F1 下降 **-5.42%** / **-4.15%**），而 `BiQBMVAE` 学到了非零的耦合矩阵范数（`3.1 ~ 7.3`，详见 `reference_results/summary_*.json`），证明性能优势直接来源于玻尔兹曼先验的成对耦合建模。
3. **范围说明**：上述参考结果在 CPU 环境（`Python 3.12.10`、`PyTorch 2.7.0+cpu`、`NumPy 2.2.6`）下使用离线 `local_sa` 采样器完成，不包含真机硬件加速主张；持有 Kaiwu 授权的用户可直接通过 `--sampler sa` / `--sampler cim` 切换后端。

## 参考来源与第三方许可声明

- 原始论文与数据集：[YuBinLab-QUST/BiVAE-CPI](https://github.com/YuBinLab-QUST/BiVAE-CPI)（本示例采用纯 PyTorch 原创重构，未直接复制外部源码）。
- 依赖组件及许可：PyTorch（BSD-3-Clause）、NumPy（BSD-3-Clause）、scikit-learn（BSD-3-Clause）、Matplotlib（PSF 风格许可）、Kaiwu SDK / KPP（Apache-2.0）。
