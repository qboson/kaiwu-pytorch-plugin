# KPP QVAE 单细胞表征学习

[English](README.md)

本目录提供一个基于 `kaiwu-pytorch-plugin` 的 QVAE 单细胞表征学习实现。流程包括读取单细胞表达矩阵、训练 QVAE、提取低维表征、计算 UMAP、分析能量分布，并用细胞类型标签评估聚类质量。

## 论文中的单细胞基准结果

研究使用 CIM 对 QBM-VAE 的玻尔兹曼先验进行采样，并在六个数据集、合计超过一百万个细胞上评估模型。作者报告，衡量潜在表示能否保留生物拓扑结构的 scGraph 得分在其中五个数据集上提高了 20%–30%，免疫细胞数据集是例外。

![论文图 3e：QBM-VAE 与对照方法在六个数据集上的 scGraph 得分](scgraph-benchmark.png)

在免疫细胞数据集上，QBM-VAE 的红系分化轨迹保留得分为 0.995，scVI 为 0.993。下图三行从上至下分别按拟时序、细胞类型和批次着色。

![论文图 4d：红系分化轨迹在整合前、scVI 整合后及 QBM-VAE 整合后的对比](erythroid-trajectory.png)

图片出自 *Quantum-Boosted High-Fidelity Deep Learning* 图 3e、4d。[论文原文](https://arxiv.org/pdf/2508.11190)

## 数据
示例使用数据可以在https://www.kaggle.com/datasets/redwoodz/immune-data下载

## 依赖

请在仓库根目录运行安装命令。如果已安装与示例兼容的 KPP，可以跳过第一条命令。

```bash
python -m pip install .
python -m pip install anndata scanpy leidenalg scib-metrics scgraph-eval scikit-learn seaborn tqdm
```

Apple Silicon Mac 用户运行示例前，请先执行 `export NUMBA_THREADING_LAYER=workqueue`。

## License 激活

运行脚本与 notebook 会自动进行 Kaiwu SDK 授权门控：有效缓存 license
会被复用并输出 `[license] OK (cached)`；无缓存时，notebook 会在当前
cell 内提示输入凭证对，脚本在终端提示输入，完成后输出
`[license] OK (activated)`。非交互环境（CI、管道 stdin）会直接给出
激活指引而非 SDK 原始报错。也可以从仓库根目录一次性手动激活：

```bash
python example/license_activate.py
```

或在运行前导出 `USER_ID` / `SDK_CODE`（见
`docs/source/getting_started/installation.md` 的 "Kaiwu SDK
Configuration & License" 一节）。

## 文件结构

```text
kpp_qvae/
├── models.py                  # QVAEEncoder / QVAEDecoder / CellQVAE
├── trainer.py                 # 数据准备、模型构建、训练循环、表征和 energy 提取
├── visualization.py           # 训练曲线、UMAP 和 energy 图
├── train_qvae_cell.py         # 命令行入口
├── evaluate_benchmark.py       # 统一评估入口
├── scripts/
│   ├── train.sh               # 当前训练命令
│   ├── eval_clustering.sh                # 聚类评估命令
│   └── eval.sh           # 综合评估命令
└── README.md
```

## 输入预处理

`Trainer.adata_to_array` 将 `AnnData.X` 转成原始 float32 矩阵，再将该矩阵传给
`Trainer.make_loaders`，后者先划分细胞索引。使用 `--loss-type bernoulli` 时，
若训练集范围超出 `[0, 1]`，只使用训练细胞拟合 min-max 归一化范围。
训练、验证和全量评估使用同一变换，并将结果裁剪到 `[0, 1]`。
因此，验证集极值不会影响训练输入或训练偏置。默认的 `mse` 模式不缩放表达值。

## 训练

默认数据为：

```text
../immune_processed.h5ad
```

默认观测字段：

```text
batch_key = batch
labels_key = final_annotation
```

运行训练：

```bash
bash scripts/train.sh
```

快速检查：

```bash
python train_qvae_cell.py \
  --epochs 1 \
  --sampler-type sa \
  --loss-type mse \
  --representation q \
  --output-dir ./outputs_smoke
```

指定其他数据：

```bash
python train_qvae_cell.py \
  --data-path /path/to/data.h5ad \
  --epochs 100 \
  --output-dir ./outputs_custom
```

使用与训练一致的模型参数、数据集和输出目录，添加 `--load-weights` 即可加载
`immune_kpp_qvae_best.pth`，导出细胞表征和能量。此模式使用指定的 PyTorch
设备，无需初始化采样器或取得 CIM 授权。

训练时分别保存最优权重和周期性权重。写入或替换文件失败时，训练会报错，
该路径下已有的权重文件保持不变。例如，若最优权重已保存成功，随后保存周期性权重
失败，仍可使用 `--load-weights` 加载刚保存的最优权重。

在 POSIX 系统上，每次保存成功后，权重文件都沿用临时文件仅限所有者读写的权限。
如果使用其他账号推理，请在每次保存后检查该账号的读取权限。

## 输出

训练脚本会在 `--output-dir` 下生成：

```text
immune_kpp_qvae_best.pth          # 最优模型权重
model_epoch*.pth                  # 按 --checkpoint-every 保存的中间权重
X_qvae.npy                        # QVAE 表征矩阵
immune_kpp_qvae.h5ad              # 写入 X_qvae 和 QVAE_Energy 的 AnnData
training_history.csv              # 训练指标
training_curves.png               # loss / reconstruction / KL gradient surrogate 曲线
qvae_umap_labels_batches.png      # cell type 和 batch UMAP
qvae_energy_umap.png              # energy UMAP
qvae_energy_by_celltype.png       # cell type energy 分布
```

重构和 KL 曲线记录未经 KL 权重或权重衰减处理的原始 batch 损失项。每次 `QVAE.loss` 调用均将 `last_recon_loss` 和 `last_kl_loss` 更新为脱离计算图的标量张量，供日志使用；用于优化的总损失仍包含 `kl_beta` 和权重衰减。

## 评估

统一评估入口为 `evaluate_benchmark.py`，通过 `--metrics` 选择要运行的评估项：

|评估方法|作用|
|----|----|
|clustering   |     Leiden 聚类指标：ARI, AMI, NMI, Homogeneity, FMI（越高越好）|
|classification |   Logistic Regression 下游细胞类型分类 |
|scib     |         scIB 生物保留和批次校正指标，即是否既保留了细胞类型结构，又消除了不必要的批次效应 |
|scgraph |          scGraph 图结构评价 |
|dpt  |             DPT 伪时序和轨迹一致性，即是否能产生合理的细胞发育/状态变化顺序 |
|all |              运行以上所有评估项 |

只跑聚类评估：

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --metrics clustering
```

跑分类评估：

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --metrics classification
```

跑多个评估项：

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --batch-key batch \
  --metrics clustering,classification,scib,scgraph
```

跑 DPT：

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --metrics dpt \
  --root-cell-type HSPCs
```

`bash scripts/eval.sh` 等价于运行 `--metrics clustering`。结果会保存为对应的 CSV，并汇总到：

```text
<output_dir>/X_qvae_benchmark_summary.csv
```
## 关键参数

```text
--latent-dim      默认 256
--num-visible     默认 128
--num-hidden      默认 128
--sampler-type    sa 或 cim
--loss-type       默认 mse；可选 mse 或 bernoulli
--representation  默认 q；可选 zeta 或 q
--kl-beta         默认 1e-5
--dist-beta       默认 10.0
--lr              默认 1e-4
--rbm-lr          默认 1e-3
```

历史日志键 `kl` 与 `neg_elbo` 分别保存 KL 梯度替代项与训练目标。它们为兼容 CSV 而保留，都不是归一化的 KL/ELBO 估计；早停选择的是该训练目标，而非归一化似然。
