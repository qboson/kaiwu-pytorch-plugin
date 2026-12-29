# PyTorch 模型的特征选择（AIFS）

[English](README.md)

`FeatureSelectionWrapper` 为输入维护二元掩码。PyTorch 训练模型权重，每隔 `mask_update_epochs` 轮，求解器更新一次掩码，目标是保留 `cardinality_k` 个特征（惩罚权重由 `cardinality_penalty` 控制）。封装器还支持可选的 AIFS 稳定性扩展：可学习替换向量（`learnable_replacement=True`）、掩码导数 EMA 平滑（`ema_decay`）、单次更新最大翻转数限制（`max_support_changes`）、`"full"` / `"diagonal"` / `"first_order"` 曲率模式，以及有限精度拆分模拟退火后端（`solver="split_sa"`）。训练后用 `selected_indices()` 读取保留的特征索引。

交替伊辛特征选择（AIFS）利用任务损失对输入掩码的梯度和 Hessian 矩阵构建二次近似，再将特征数量约束加入 QUBO，由求解器选择下一轮训练使用的特征。

![FeatureSelectionWrapper 的权重训练与 QUBO 掩码更新时序图](feature-selection-sequence.svg)

## 用 CPU 检查特征选择的稳定性

安装 KPP 后，从仓库根目录运行 `python example/feature_selection/selection_stability.py`。
脚本使用合成读数和本地求解器 `local_search`，无需激活许可、购买算力或安装额外依赖。

四路读数只能保留两路。第 0、1 路探头测量同一间屋子的温度，测量噪声相互独立。
第 2 路测室外温度，第 3 路只有噪声。目标值同时受室内外温度影响。

脚本对 256 行训练数据做 32 次有放回抽样。每轮先用抽出的数据拟合岭回归，
再固定权重，让 AIFS 在同一批 64 行校准数据上选出两路。脚本还用相同权重逐一检查
全部六种组合。作为对照，相关性法只看本轮训练样本中各列与目标的相关程度，
可能把两个名额都给室内探头。观察两种信号同时入选的次数，就能分辨换探头和丢失信号。

全部选择完成后，脚本用完整训练集为每种入选组合重新拟合权重，在 512 行新数据上
计算均方误差，按各组合的入选次数加权平均，另列不限预算的四路结果。

最后两行复现一个特意挑出的反例（随机种子 4056）。训练抽样和测试数据保持不变，
校准集从全部 64 行减到前 4 行。脚本分别统计 AIFS 与逐一检查选中相同组合的次数，
以及 AIFS 保留两种信号的次数。两种方法即便选了不同的组合，也可能都漏掉室外温度。
可以改动 `calibration_check` 的种子，观察结果怎样变化。

## 运行 CIM 示例

从仓库根目录运行 `python -m pip install . -r requirements/requirements_example.txt` 安装依赖。两个脚本都会提交 CIM 真机任务。运行前将所选脚本的 `KAIWU_PROJECT_NO` 改为有配额的项目编号。通过环境变量初始化 SDK 许可时，同时设置 `LICENSE_USER_ID` 和 `LICENSE_SDK_CODE`。

| 从仓库根目录运行 | 任务 |
| --- | --- |
| `python example/feature_selection/linear_regression_solvers.py` | 在同一组合成回归数据上依次运行局部搜索、模拟退火和 CIM，比较均方误差和选中的特征。 |
| `python example/feature_selection/neural_network_kaiwu_cim.py` | 使用 CIM 为 CNN、RNN 和 LSTM 选择特征，输出分类损失、准确率和特征索引。 |

对照输出中的 `selected_features` 和合成数据预设的 `signal_features`，可检查掩码找回了哪些信号特征。脚本输出的损失和准确率在训练数据上计算。

## AIFS 单细胞组学实验结果

AAAI 已录用论文 *Large-Scale Feature Selection with a Coherent Ising Machine: Methods and Applications to Single-Cell Omics Data* 提出交替伊辛特征选择（AIFS）：固定掩码时训练预测模型，固定模型权重时构建 QUBO，并用模拟退火（SA）或相干伊辛机（CIM）更新掩码。以下为论文在真实单细胞数据上的结果，本目录的两个脚本使用合成数据；完整实验代码与预处理数据见 [AIFS 代码仓库](https://github.com/bingozhyr/AIFS) 和 [Zenodo 数据集](https://doi.org/10.5281/zenodo.25151160)。

### 约 10 个基因的预测效果

| 任务与指标（越高越好） | AIFS–SA | AIFS–CIM | 对照方法 |
| --- | --- | --- | --- |
| CBMC：用 RNA 预测 13 个蛋白标记，取各标记测试 R² 的平均值 | 0.5105 ± 0.0066（9.2 个基因） | 0.5105 ± 0.0066（9.2 个基因） | Lasso 为 0.3131，使用 Lasso 选出的基因重新拟合后为 0.4839 |
| Baron 人胰腺：在留出的供体上评估细胞类型分类，取宏平均 F1 | 0.7249 ± 0.0182（8.67 个基因） | 0.7166 ± 0.0662（9.33 个基因） | mRMR 选取 10 个基因并重新拟合后为 0.7211 ± 0.0763 |

括号中为跨折平均选取的基因数。两种求解器在 CBMC 上取得相同的平均 R²；在胰腺分类上，三种方法的平均 F1 均接近 0.72。

### QUBO 求解时间

![CBMC 和胰腺任务中 SA 与 CIM 的中位 QUBO 求解时间，对数刻度](qubo-solve-time.png)

| 任务 | SA 中位耗时 | CIM 中位耗时 | SA / CIM |
| --- | ---: | ---: | ---: |
| CBMC 蛋白标记预测 | 117.17 ms | 1.029 ms | 113.9 倍 |
| 胰腺细胞类型分类 | 400.51 ms | 2.637 ms | 151.9 倍 |

**CIM 的优势体现在特征掩码更新时的 QUBO 求解。** 在 CBMC 和胰腺任务上，CIM 分别将中位求解时间缩短至 SA 的约 1/114 和 1/152。SA 每次采样 32 次，从首次退火开始计时，到首次达到该次调用找到的最佳状态为止；CIM 每次返回 512 个样本，采用硬件报告的计算时间。网络传输、排队、曲率矩阵构建和后处理均未计入。

### 约 200 个基因的小鼠脑空间表达重建（表 1、表 2）

| 方法 | 平均基因数 | MSE（越低越好） | R²（越高越好） |
| --- | ---: | ---: | ---: |
| AIFS–SA（全精度） | 201.0 | 0.8336 ± 0.0071 | 0.4241 ± 0.0049 |
| AIFS–SA（14 位精度） | 200.8 | 0.8288 ± 0.0077 | 0.4275 ± 0.0053 |
| STG | 204.0 | 0.8494 ± 0.0025 | 0.4133 ± 0.0017 |
| ReconST | 204.2 | 0.8709 ± 0.0117 | 0.3984 ± 0.0081 |
| LassoNet | 214.6 | 1.2346 ± 0.0319 | 0.1472 ± 0.0220 |
| 高变基因（HVG） | 200.0 | 1.0814 ± 0.0105 | 0.2530 ± 0.0072 |

在外部 MERFISH 数据（1,122 个共享特征）上，14 位精度的 AIFS–SA（对应 AIFS 仓库中的本地精度适配与拆分后端 `--backend split_sa`）取得最低的平均重建误差。全精度 AIFS–SA 所选基因的空间自相关指标 Moran’s I 为 0.1973，高于 LassoNet 的 0.1918 和 HVG 的 0.1305。按细胞分类层级评估时，全精度 AIFS–SA 在 subclass、supertype 和 cluster 三个较细层级的解释方差占比最高，HVG 在最粗的 class 层级最高。

### AIFS 仓库与本示例的区别

KPP 中的 `FeatureSelectionWrapper` 是面向任意 PyTorch 模型的通用封装，现已同步 AIFS 的核心掩码更新机制（`learnable_replacement`、`cardinality_penalty`、`ema_decay`、`max_support_changes`、分块 `"full"` / `"diagonal"` / `"first_order"` 曲率以及 `solver="split_sa"`）。独立的 [AIFS 代码仓库](https://github.com/bingozhyr/AIFS) 面向论文完整复现，主要区别如下：

- **面向任务的完整训练管线**：为广义线性模型提供专用解析曲率求解与最优目标检查点（`aifs glm`），并为神经网络重建提供“预训练—交替选特征—固定特征微调”三阶段训练脚本（`aifs neural`）。
- **内置求解器运行时**：面向 Linux x86-64 与 Python 3.11，内置 Kaiwu CPU FastSA 运行时，本地全精度（`--backend sa`）和 14 位精度拆分（`--backend split_sa`）无需单独安装或激活 Kaiwu SDK；线性 `aifs_l0` 任务可选调用物理 CIM（`--backend cim --allow-cloud`，使用 `KAIWU_PROJECT_NO` 及首次授权所需的 `KAIWU_USER_ID`、`KAIWU_SDK_CODE`）。
- **完整基准、对照方法与示例记录**：配套 [Zenodo 预处理数据](https://doi.org/10.5281/zenodo.25151160)（`aifs-paper-data-1.1.0.tar.gz`），包含 5 项 5 折回归/分类任务与 1 项 5 折神经网络重建任务、多种基线方法（Lasso、mRMR、HC、FAE、STG、ReconST、LassoNet、HVG），以及 3 个已记录的单折运行结果与绘图脚本（支持 `aifs-example --render-only` 离线重绘）。

## 相关研究

Wei 等人将特征与标签的关联及特征间的冗余写成 QUBO，用相干伊辛机（CIM）选择特征，再用 XGBoost 评估筛选结果。本文示例则在 PyTorch 模型训练期间更新掩码。[A versatile coherent Ising computing platform](https://www.nature.com/articles/s41377-025-02178-1)
