# 多工况分类任务中的 QMoE 路由

[中文](README_ZH.md) | [English](README.md)

当一种工况的样本占多数时，各专家会分到多少工作？本例用两种路由分别训练同一个稀疏 PyTorch 分类器。贪心 Top-k 为每条观测独立选取专家，QMoE 每次为最多八条观测联合选择专家。两种路由对每条观测都恰好调用 `top_k` 个专家。

## 快速运行

在仓库根目录安装插件并运行 CPU 对照。数据由脚本在内存中生成，无需下载数据集或安装额外依赖。

```sh
python -m pip install .
python example/qmoe/qmoe_routing_example.py --sampler compare --epochs 10
python example/qmoe/qmoe_routing_example.py --sampler local --out-json runs/local.json
```

| `--sampler` | 路由与求解方式 |
| --- | --- |
| `compare`（默认） | 依次运行 `greedy` 和 `local`，共用数据、初始权重和小批次顺序，并排输出指标。 |
| `greedy` | 独立的 Top-k 门控（`use_ising=False`）。 |
| `local` | 无需许可证的 Ising 本地搜索。从四组由种子确定的自旋初值出发，每步翻转收益最大的自旋，直到单次翻转无法改善目标值。 |
| `sa` | 使用 Kaiwu `SimulatedAnnealingOptimizer` 在本地执行模拟退火。运行前需激活 SDK 许可证。 |
| `cim` | 使用 Kaiwu `CIMOptimizer` 和 8 位 `PrecisionReducer`。需要已授权的账户、网络和真机配额。SDK 等待每次求解返回，并使用当前工作目录下的 `qmoe_cim_checkpoints/` 保存检查点。 |

```sh
python example/qmoe/qmoe_routing_example.py --sampler greedy
python example/qmoe/qmoe_routing_example.py --sampler sa --epochs 1
python example/qmoe/qmoe_routing_example.py --sampler cim --epochs 1
```

批大小为 32 时，训练一轮再完成最终评估，共调用 Ising 采样器 112 次。训练用 48 个块，最终评估的训练集和验证集分别用 48 和 16 个块。使用 CIM 时可按此估算排队时间和配额需求。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--epochs` | 15 | 遍历训练集的轮数 |
| `--batch-size` | 32 | 每个小批次的观测数 |
| `--num-experts` | 4 | 可用专家数 |
| `--top-k` | 2 | 每条观测选取的专家数 |
| `--balance-penalty` | 1.0 | 专家负载惩罚项的权重 |
| `--coupling-strength` | 0.5 | 可学习专家对耦合项的系数 |
| `--seed` | 42 | 控制数据生成、模型初始化、打乱顺序及本地搜索与 SA 采样 |
| `--device` | `cpu` | PyTorch 设备，可选 `cpu`、`cuda`、`auto`。Ising 矩阵在 CPU 上构造。 |
| `--out-json` | 省略 | 将指标写入 JSON，键为 `greedy` 或 `ising`，对照模式两个键都有。各组均记录所用采样器。 |

## 数据与路由目标

分类标签是三个等角间隔方向之一。传感器有 −40°、−15°、20°、40° 四种安装角，两个数据集中的工况比例均为 5:1:1:1。每条观测包含四个坐标，其中两个在半径为 2 的圆上表示旋转后的方向，另两个在单位圆上表示安装角。各坐标分别叠加标准差为 0.2 的独立高斯噪声。脚本按种子生成 384 条训练样本，再生成 128 条验证样本。模型通过 `QMoELayer` 的 4→16→4 GELU 专家提取特征，接线性三分类头。两组均使用交叉熵和 Adam，学习率为 0.015。

设一个块有 $T$ 条观测和 $E$ 个专家。二元变量 $z_{te}\in\{0,1\}$ 表示是否为观测 $t$ 分派专家 $e$，$p_{te}$ 是门控 softmax 概率，$k$ 为 `top_k`。忽略与分派无关的常数后，路由器最小化以下 QUBO 目标。

$$
-\sum_{t,e}p_{te}z_{te}
+\lambda_c\sum_t\left(\sum_e z_{te}-k\right)^2
+\lambda_b\sum_e\left(\sum_t z_{te}-Tk/E\right)^2
+\gamma\sum_t\sum_{e<f}J_{ef}z_{te}z_{tf}.
$$

$\lambda_c=4$ 约束每条观测选取的专家数。$\lambda_b$ 控制负载惩罚，每个专家的目标分派量为 $Tk/E$。可学习的对称矩阵 $J$ 对角线为零，记录专家对共同入选的偏好，其作用由 $\gamma$ 缩放。路由器解码 Ising 样本，保留能量最低的候选解，修复专家数偏离 $k$ 的观测，再用重新归一化的门控权重汇总已选专家的输出。

## CPU 实测对照

运行上面的 10 轮 `compare` 命令，种子为 42，其余参数取默认值。环境为 Core i5-12600KF、Windows、Python 3.12.14、PyTorch 2.15.0+cpu（单计算线程）、NumPy 2.5.5、Kaiwu 1.4.4。

| 指标 | 贪心 Top-k | QMoE（本地搜索） |
| --- | ---: | ---: |
| 训练准确率 | 100.00% | 100.00% |
| 验证准确率 | 100.00% | 100.00% |
| 训练交叉熵 | 0.00015 | 0.00092 |
| 验证交叉熵 | 0.00086 | 0.00270 |
| 验证集各专家负载（编号 0 至 3） | [87, 0, 41, 128] | [64, 64, 64, 64] |
| 负载变异系数（CV） | 0.75138 | 0.00000 |
| 归一化路由熵 | 0.72618 | 1.00000 |
| 活跃专家数 / 总专家数 | 3/4 | 4/4 |
| 总耗时（秒） | 0.33503 | 0.68025 |
| 其中采样器耗时（秒） | 0.00000 | 0.09245 |

准确率和交叉熵均使用最终权重计算。负载指标统计整个验证集的 $128k$ 次分派。CV 为各专家负载的总体标准差除以均值。设 $q_e$ 为专家 $e$ 获得的分派占比，归一化熵为 $-\sum_{q_e>0}q_e\log q_e/\log E$。CV 越低、熵越高，说明负载越均匀。总耗时覆盖训练及最终的训练集、验证集评估，采样器耗时累加同一期间的 `solve` 调用时间。计时从进程启动和模型初始化之后开始。

在这个种子下，两组都正确预测了全部 128 条验证样本。联合路由将 256 次分派平均分给四个专家，总耗时增加 0.34522 秒。该结果对应本例的合成任务和本地求解器。
