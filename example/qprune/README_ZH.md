# 8 × 8 手写数字分类器的结构化剪枝

[English](README.md)

一个 MLP 去掉一半隐藏单元后，还能正确识别多少手写数字？本示例在 scikit-learn 自带的手写数字上训练一个 64–48–10 的 ReLU 分类器，在相同保留宽度下比较贪心激活剪枝与考虑单元冗余的 Ising 剪枝。两种方法都得到由两个较小的 PyTorch 线性层组成、可继续训练的模型。

## 在仓库根目录运行

```bash
python -m pip install .
python -m pip install -r example/qprune/requirements.txt
python example/qprune/qprune_digits_example.py --sampler compare --train-epochs 15 --finetune-epochs 5 --out-json digits.json
```

安装依赖后，`compare`、`local` 和 `greedy` 均可离线运行。脚本打印 JSON，加上 `--out-json` 即可将同一份报告写入文件。报告包含保留单元的索引，以及取值在 0 到 1 之间、未经舍入的准确率。

| `--sampler` | 选择方式 |
| --- | --- |
| `compare`（默认） | 训练一次，从相同权重分别运行 `greedy` 和 `local`。 |
| `greedy` | 按激活范数从大到小保留单元。 |
| `local` | 设置随机种子，从八个初始状态出发，每步翻转一个或两个自旋，局部搜索 Ising 解。 |
| `sa` | 用 Kaiwu SDK 在 CPU 上运行模拟退火，需要已激活的 SDK 许可证。 |
| `cim` | 通过 Kaiwu SDK 的 8 位精度转换器提交 Ising 问题，并等待远端求解结果。需要已授权账号、网络连接和 CIM 配额。 |

使用 SDK 求解器前，可运行 `python example/license_activate.py` 激活一次许可证。模拟退火命令为 `python example/qprune/qprune_digits_example.py --sampler sa`。提交 CIM 任务时将选项改为 `--sampler cim`。

| 其他选项 | 默认值 | 含义 |
| --- | ---: | --- |
| `--keep-ratio` | 0.5 | 隐藏单元的保留比例，取值范围为开区间 (0, 1)。 |
| `--redundancy-weight` | 0.6 | QPrune 同时保留两个相关单元时承担的代价，取非负值。 |
| `--train-epochs` / `--finetune-epochs` | 15 / 5 | 稠密训练和剪枝后微调的轮数。微调设为 0 可只观察刚剪枝时的准确率。 |
| `--seed` | 42 | 控制数据划分、初始化、批次顺序以及本地搜索或模拟退火的随机性。 |
| `--device` | `cpu` | PyTorch 设备，也可选 `cuda` 或 `auto`（有 CUDA 时使用 CUDA）。 |
| `--out-json` | 省略 | JSON 报告的输出文件路径。 |

## QPrune 如何选择单元

按数字类别分层划分出 1,437 张训练图像和 360 张独立测试图像，像素值统一除以 16。初始化时，让 16 个隐藏单元复制另外 16 个单元的偏置，并在复制的权重上加入标准差为 0.01 的高斯扰动。随后所有单元各自训练，初始相关的特征也可以逐渐分化。

剪枝只用训练图像做校准。$s_i$ 表示单元 $i$ 在 ReLU 之前的输出 L2 范数除以全层最大范数，$R_{ij}$ 表示两个单元在 ReLU 之前的输出之间的 Pearson 相关系数绝对值。令 $x_i=1$ 表示保留单元 $i$，将保留比例乘以原始宽度后取最近整数，并限制在 1 至 47 之间，得到目标宽度 $k$。QPrune 最小化以下 QUBO 目标函数。

$$
E(x) = -\sum_i s_i x_i
       + \lambda \sum_{i<j} R_{ij} x_i x_j
       + 4\left(\sum_i x_i-k\right)^2 .
$$

$\lambda$ 对应 `--redundancy-weight`。QPrune 对该 QUBO 的 Ising 形式采样，必要时修正掩码，使保留数量等于 $k$。贪心基线直接保留 $s_i$ 最大的 $k$ 个单元。两种方法都调用 `prune_sequential_pair()`，裁切第一层对应的输出行和分类层对应的输入列，立即评估，再按相同批次顺序微调。两个训练阶段均使用 Adam，批次大小为 64，稠密训练与微调的学习率分别为 0.003 和 0.001。

## CPU 实测结果

上面的对照命令运行一次，随机种子为 42。处理器为 Intel Core i5-12600KF，PyTorch 使用一个 CPU 线程。软件版本为 Python 3.12.14、PyTorch 2.15.0+cpu、scikit-learn 1.9.1 和 Kaiwu 1.4.4。

| 模型 | 隐藏层宽度 | 参数量 | 每张图像的线性层 FLOPs | 稠密模型或刚剪枝时的准确率 | 微调 5 轮后的准确率 | 保留单元平均冗余 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 稠密模型 | 48 | 3,610 | 7,104 | 95.56% | — | — |
| 贪心剪枝 | 24 | 1,810 | 3,552 | 75.00% | 92.78% | 0.3766 |
| QPrune（本地搜索） | 24 | 1,810 | 3,552 | 72.78% | 94.44% | 0.2365 |

两种压缩模型的参数均减少 49.86%，隐藏层宽度和线性层 FLOPs 均减少 50%。每张图像经过线性层时，每个权重计一次乘法和一次加法，偏置和 ReLU 运算不计入。`mean_kept_redundancy` 是选择单元时所有保留单元对的 $R_{ij}$ 均值，每对只计一次。本次划分中，QPrune 保留单元之间的相关性更低。刚剪枝时，贪心模型多识别对 8 张测试图像。微调后，QPrune 在 360 张中答对 340 张，比贪心模型的 334 张多 6 张。
