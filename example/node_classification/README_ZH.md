# GCN 与 KPP RBM 的节点分类

**语言版本：** [中文](README_ZH.md) | [English](README.md)

本示例为同一张图中的每个节点预测类别。可训练的稀疏 GCN 提供主分类路径，
可选残差分支使用 KPP 的 `RestrictedBoltzmannMachine` 学习采样能量表示。
默认流程在 CPU 上运行，无需 Kaiwu SDK 授权或量子硬件。

## 运行

在仓库根目录执行，按安装指南准备支持的 Python 版本和 CPU PyTorch。示例不增加额外依赖。

```bash
python -m pip install .
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -m example.node_classification.train \
  --dataset sbm --epochs 50 --seeds 0 1 2
```

`sbm` 离线生成一个小型同配随机块图，用于检查训练流程；其准确率不能作为 Cora 基准结果。

下载固定版本的 Cora 文本文件，并使用五个模型随机种子运行：

```bash
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -m example.node_classification.train \
  --dataset cora --download --epochs 200 --patience 50 --seeds 0 1 2 3 4 \
  --output example/node_classification/results/cora.json
```

仅指定 `--download` 时下载，文件缓存在 `example/node_classification/data/`。
加载器核对固定 [tkipf/pygcn Cora 镜像](https://github.com/tkipf/pygcn/tree/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora)
的 SHA256，按原节点 ID 解析文本，不加载 pickle 或解压归档。
已有文件可以通过 `--data-dir PATH` 指定，无需再次下载。

## 模型与目标函数

| 方法 | 分类器 | 辅助采样能量项 |
|---|---|---|
| `gcn` | 两层图卷积 | 无 |
| `gcn-rbm-no-cd` | 相同 GCN 加 KPP RBM 残差分支 | 无 |
| `gcn-rbm` | 相同 GCN 加 KPP RBM 残差分支 | 默认使用 CD-k |

两个 RBM 版本的结构、参数量和初始化完全相同。残差读出层从零开始，
GCN 主分类路径始终保留，因此可以区分收益来自采样训练，还是增加了表示分支。

图卷积使用对称归一化 `D^-1/2 (A + I) D^-1/2`；重复边、反向引用和自环只计一次，
消息传递使用稀疏矩阵。第一层 GCN 的隐藏表示投影成可见概率 `p`，
KPP 的可微隐藏条件均值 `sigmoid(p W + b_hidden)` 输入残差读出层。
监督梯度可以传到 GCN、概率投影和 RBM 耦合参数。

```text
loss = cross_entropy(训练节点预测, 训练节点标签)
     + cd_weight * (mean E(正相状态) - mean E(负相状态))
E(v, h) = -v·b_visible - h·b_hidden - vᵀWh
```

能量与能量差目标直接复用 KPP。正相可见状态来自**训练节点**概率的 Bernoulli 采样。
默认 CD-k 交替使用 KPP 的可见／隐藏条件概率，在最终能量估计中使用隐藏条件均值降低方差。
正负状态均 detach：辅助项更新 RBM 参数，交叉熵训练整个分类器。
Gibbs 采样使用独立随机数生成器，使同结构对照中的 dropout 随机流保持一致。
CD-k 近似似然梯度，报告中的能量差数值不是校准后的负对数似然。

通过 `--cd-weight`、`--cd-steps`、`--embedding` 和 `--rbm-hidden` 调整该分支。
默认 RBM 只有 16 个可见变量和 16 个隐藏变量，规模不随图节点数增长。
图计算仍在经典稀疏 PyTorch 流程中完成。

## 评估口径

Cora 包含 2,708 个节点、1,433 个特征和七个类别，特征按行归一化。
固定 `--split-seed 42` 为每类选择 20 个训练节点，再选择 500 个验证节点和 1,000 个测试节点，
其余节点不参与监督损失。这是自定义分层划分，与固定 Planetoid 划分不同。

采用**传导式**节点分类：完整图结构与所有节点特征可以参与消息传递。
训练损失只读取训练标签，验证交叉熵选择检查点并控制早停，恢复检查点后才评估测试准确率。
模型随机种子改变初始化、dropout 和采样；所有方法共享数据划分与训练设置。

JSON 报告记录各次实验的选中轮次、验证／测试指标、采样数、参数量、训练轨迹和运行时间，
并附包版本与数据／划分哈希。标准差使用样本估计。
计时包括训练、验证和最终评估，不包括安装、加载数据及创建模型／优化器。
是否提升准确率或速度需要实验判断，示例不预设 RBM 的收益。

### 实测 CPU／Gibbs 对照

上述 Cora 命令采用划分种子 42、模型种子 0–4，在 Python 3.12.3、PyTorch 2.7.0+cpu、
Kaiwu 1.4.4、KPP 0.4.0 环境中使用单个 CPU 线程：

| 方法 | 参数量 | 测试准确率，均值 ± 样本标准差 | 单次平均时间 |
|---|---:|---:|---:|
| GCN | 92,231 | 79.70% ± 0.40% | 6.58 秒 |
| GCN + RBM，不使用 CD | 93,678 | 78.24% ± 0.29% | 7.04 秒 |
| GCN + RBM，Gibbs CD-1 | 93,678 | 79.94% ± 0.77% | 7.17 秒 |

完整 15 次实验共耗时 108.66 秒，包含启动和加载数据，进程峰值常驻内存约 460 MiB。
本贡献的其他验证作业未与此轮实验并发。这是单个自定义划分上的描述性结果，
判断普遍准确率收益或量子计算收益仍需更多划分／种子及真实硬件测量。

## 可选 Kaiwu 软件模拟退火

`sa` 选项通过真实 KPP `RBM.sample()` 完成 Ising 转换和辅助自旋解码。
使用环境变量 `KAIWU_USER_ID` 与 `KAIWU_SDK_CODE` 提供自己的 SDK 授权信息，
程序用于激活，报告不会写入这些值。

```bash
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -m example.node_classification.train \
  --dataset sbm --methods gcn-rbm --sampler sa --sa-reads 16 \
  --epochs 2 --seeds 0 --output example/node_classification/results/sa.json
```

缺少授权信息时，CLI 在 SDK 交互提示之前退出。该模式使用本地单进程退火器，
负相状态定义退火器驱动的能量代理，不等同于校准后的玻尔兹曼分布或 Gibbs CD-k。
请与 Gibbs 分开比较；报告记录实际返回样本数。
本贡献未成功运行授权 SA 采样，不宣称 GPU 或 CIM 硬件结果。

## 测试、引用与许可

```bash
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -I -m pytest tests/test_node_classification.py -q -o addopts=''
```

测试覆盖稀疏归一化／置换等变性、节点 ID 映射、划分隔离、KPP 条件能量穷举、
端到端梯度、原生 Ising 采样接口、同结构消融和真实离线 CLI 训练。
接口测试使用受控求解器，不代表硬件验证。

实现为原创，遵循仓库 Apache-2.0 许可；未引入第三方源码，占比 0%。
复用既有依赖：PyTorch 提供张量／图计算（BSD 类许可），KPP 提供 RBM（Apache-2.0），
Kaiwu SDK 提供可选软件退火（沿用其供应商许可）。Cora 是外部输入，数据文件不提交到仓库。

- Kipf 与 Welling：[Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907)。
- Hinton：[Training Products of Experts by Minimizing Contrastive Divergence](https://www.cs.toronto.edu/~hinton/absps/fastnc.pdf)。
