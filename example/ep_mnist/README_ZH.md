# MNIST 均衡传播示例

## EPIC-CIM 论文介绍

Yin 等人在 [EPIC-CIM: Training Convolutional Neural Networks on a Coherent Ising Machine via Equilibrium Propagation](https://arxiv.org/abs/2607.16271)（2026）中研究了一个问题：当卷积特征和分类结果都由离散采样得到时，如何训练卷积网络？

论文将隐藏特征和类别输出表示为 ±1 自旋。网络能量由三部分组成：卷积响应与隐藏自旋的匹配项、隐藏自旋与输出自旋的线性耦合项，以及鼓励恰好选中一个类别的 one-hot 惩罚项。

均衡传播（Equilibrium Propagation，EP）固定网络权重，对同一张图像求解两次 Ising 问题：

1. **自由相**不提供标签，网络根据图像得到隐藏特征和类别预测。
2. **微扰相**加入由 `beta` 控制的监督项，使目标类别对应的状态能量更低。由于输出自旋与隐藏自旋相互耦合，标签也能影响隐藏特征。

比较两相中自旋关联的变化，就能得到更新连接权重的信号，无需对离散采样过程求导。

## 示例如何映射到相干伊辛机（CIM）

`EPConv2d` 的每个通道产生 8 × 8 个隐藏自旋，加上 `EPLinear` 的 10 个类别自旋，8 通道和 12 通道模型分别包含 522 和 778 个模型自旋。`output_penalty` 控制 one-hot 惩罚强度。训练时，PyTorch 固定两相采样得到的自旋状态，以两相能量差除以 `beta` 作为目标函数，对模型参数求导。

训练脚本默认使用 Kaiwu 模拟退火（SA）。使用 CIM 时，可将真机采样器传给 `equilibrate`，分别求解两相。

```python
import kaiwu as kw
from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation

conv = EPConv2d((1, 28, 28), out_channels=12, kernel_size=7, stride=3)
model = EquilibriumPropagation([conv, EPLinear(conv.out_features, 10)], output_penalty=1.0)

cim = kw.cim.CIMOptimizer(task_name="ep_mnist", wait=True, task_mode="OPTIMIZATION")
sampler = kw.cim.PrecisionReducer(cim, precision=8)
free = model.equilibrate(inputs, sampler)
nudged = model.equilibrate(inputs, sampler, targets, beta=2.0)
```

## 安装与运行

需安装 Python 3.10+、Kaiwu SDK、PyTorch 及 torchvision（兼容范围见[仓库 README](../../README_ZH.md)）。
实际调用模拟退火前，请先在本地初始化 SDK 授权。

```sh
python -m pip install -e .
python -m pip install -r example/ep_mnist/requirements.txt
python example/ep_mnist/train_mnist.py --device cuda --conv --channels 12 --output-penalty 1.0 --crop --normalize --optimizer adam --lr 0.0008 --beta 2.0 --batch-size 64 --sa-t0 20 --sa-alpha 0.92 --sa-iterations 30 --limit-train 20000 --epochs 6 --data-dir data --output-dir runs/ep-conv12-cuda
```

使用 `--device cuda:N` 选择 GPU（或 `--device cpu` 在 CPU 运行）。
快速检查可增加 `--limit-train 20 --limit-eval 20`；调参可使用 `--validation-only`，不加载测试集。

官方 60000 张训练图划出 5000 张验证图，10000 张官方测试图仅在最后一轮完成后评估。
`--split-seed` 与训练用的 `--seed` 分开控制。

## 模型与输出

`EquilibriumPropagation` 支持卷积（`--conv`，`EPConv2d`，核大小 7、步长 3）和全连接
（`EPLinear`，默认 `784-128-10`）两种 ±1 自旋网络。每批计算自由相与微扰相，通过两相能量差求导更新参数，
预测使用自由相的输出层场。

卷积 EP 配合纯全图 Kaiwu 模拟退火在官方 10000 测试集上达到 90% 以上准确率时，
需开启平方 one-hot 输出惩罚（`--output-penalty 1.0`）、数字中心裁剪与标准化
（`--crop --normalize`）以及 Adam 优化器（`--optimizer adam`）。

```sh
python example/ep_mnist/train_mnist.py --device cuda --data-dir data --evaluate runs/ep-conv12-cuda/checkpoint.pt --output-dir runs/ep-evaluation
```

每次使用新输出目录；每轮保存 `checkpoint.pt` 和 `summary.json`（卷积为 `summary_conv.json`）。
评估恢复模型配置和采样设置，设备由当前命令指定，输出 `evaluation.json`。
checkpoint 支持跨设备评估，不支持断点续训。

### 绘制本地训练曲线

第一轮训练完成后，即可用 Matplotlib 离线绘制已完成轮次的曲线。卷积网络读取
`summary_conv.json`，全连接网络读取 `summary.json`。使用 `--validation-only` 时也可绘制。

```sh
python example/ep_mnist/plot_training_history.py runs/ep-conv12-cuda/summary_conv.json --output-dir runs/ep-conv12-cuda/plots
```

`training_history.png` 以百分比展示训练集和验证集的准确率，`training_history.csv`
保留各轮准确率的原始小数值。若有最终测试集准确率，可在原始 JSON 中查看。

安装 Matplotlib 后，可在仓库根目录用自带的 CPU 训练记录试画，无需安装 Kaiwu SDK。

```sh
python example/ep_mnist/plot_training_history.py example/ep_mnist/reference_results/ep-full-cpu/summary.json --output-dir runs/ep-cpu-preview
```

## 参考结果

Kaiwu SA 在 MNIST 官方 10,000 张测试图像上的结果如下。

| 模型 / 来源 | 自旋数 | 训练配置 | 测试准确率 |
| --- | ---: | --- | ---: |
| `EPConv2d`（12 通道，768-10，Kaiwu SA） | 778 | `output_penalty=1.0`、裁剪+标准化、Adam（`lr=0.0008`）、20k 训练、6 轮 | **90.37%** |
| `EPConv2d`（8 通道，512-10，Kaiwu SA） | 522 | `output_penalty=1.0`、裁剪+标准化、Adam（`lr=0.0005`）、60k 训练、15 轮 | **90.30%** |
| `EPConv2d`（8 通道，512-10，Kaiwu SA） | 522 | `output_penalty=1.0`、裁剪+标准化、Adam（`lr=0.001`）、20k 训练、20 轮 | **90.21%** |
| `EPLinear`（784-128-10，Kaiwu SA） | 138 | SGD（`lr=0.05`）、55k 训练、3 轮 | **90.30%** |

表中三组卷积实验均使用 `beta=2.0`，每个温度下的迭代次数依次为 30、25 和 20。12 通道模型的降温系数为 0.92。

[EPIC-CIM 论文](https://arxiv.org/html/2607.16271v1)表 1 和第 3.2 节报告，使用全部 60,000 张 MNIST 训练图像时，测试准确率为 **92.32% ± 0.37%**。第 3.3 节的 14 位精度真机实验使用 1,000 张训练图像和 100 张测试图像，准确率为 **91%**。真机实验与上表 SA 实验的测试集规模不同，准确率不宜直接比较。

`EquilibriumPropagation.equilibrate` 内部采用整批局域场构造、`int8` 候选自旋传输及设备端参考自旋解码与按层稀疏评分。

不计求解时间，RTX 3060 相对单线程 CPU 在 12 通道模型上的加速比为 **1.20 倍**，在两个三层模型（`Conv16-512-10` 和 `Linear 784-512-256-10`）上为 **1.35～1.97 倍**。
测试共使用 2,048 个样本，每批 64 个，每个样本取 1 个候选解。

![Kaiwu SA 在 MNIST 上的卷积 EP 测试准确率收敛曲线](../../docs/_static/ep-mnist/training_curves.png)

[逐轮 CSV](../../docs/_static/ep-mnist/training_curves.csv) ·
[参考结果与来源](reference_results/)

在仓库根目录运行以下命令，可根据[卷积实验记录](reference_results/ep-conv-sa/summary.json)重新生成曲线图和 CSV 文件。

```sh
python example/ep_mnist/plot_reference_results.py --output-dir docs/_static/ep-mnist
```
