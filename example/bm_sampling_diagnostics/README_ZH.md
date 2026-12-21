# 玻尔兹曼机采样诊断：可精确枚举的小例子

**语言版本**：[English](README.md) | [中文](README_ZH.md)

这是一个自包含的 CPU 小例子。它只回答一个范围很窄的问题：当玻尔兹曼机的
分布可以精确枚举时，KPP 公开采样接口返回的状态与目标玻尔兹曼分布有多接近？

这是数值诊断，不是训练示例，也不是 CIM 硬件评测。下面的 SA 参数是本例显式
选定的调度，**不是 KPP 默认值**；也不声称任何量子优势。

本示例把
[Simulated Annealing for Ising Models](../../docs/source/getting_started/tutorials/simulated_annealing.md)
中的提醒具体量化：退火结束时的配置不能自动当作无偏的玻尔兹曼样本。它也采用
[Why Quantum? Revisiting the Sampling Bottleneck](../../docs/source/getting_started/tutorials/quantum_sampling_bottleneck.md)
讨论的有效逆温度形式。模型采用全连接 `BoltzmannMachine`，与
[常见问题](../../docs/source/faq/faq.md)中的 BM/RBM 区分一致。

## 运行

按[快速入门](../../docs/source/getting_started/index.md)正常安装 KPP 并配置
Kaiwu SDK 授权。脚本复用其他求解器示例的 `ensure_license` 辅助函数。不需要
额外依赖，也不需要下载数据。

在仓库根目录运行：

```bash
python example/bm_sampling_diagnostics/run_sampling_diagnostics.py
```

如需保存 JSON 结果：

```bash
python example/bm_sampling_diagnostics/run_sampling_diagnostics.py \
  --output-dir tmp/bm_sampling_diagnostics
```

默认运行使用经典 CPU 模型和 `SimulatedAnnealingOptimizer`，不需要 CIM 真机、
checkpoint 目录或 GPU。

## 协议

* **模型。** `build_toy_model()` 在 CPU 上创建 8 自旋 `BoltzmannMachine`。
  CPU 上的 `torch.Generator` 以 42 为种子，抽取上三角耦合矩阵
  （`randn * 0.4`，再镜像成对称矩阵）和线性偏置（`randn`）。状态空间只有
  `2**8 = 256` 个状态，因此 `enumerate_exact()` 在 float64 下穷举全部状态，
  计算 `p(s) = exp(-E(s)) / sum_s' exp(-E(s'))`。
* **能量尺度。** 将 `quadratic_coef` 与 `linear_bias` 同乘 `s`，会使每个
  Hamiltonian 值乘 `s`。对这个指数族而言，`s` 就是逆温度因子：相对目标
  （`s = 1`）而言，`s > 1` 更冷。
* **SA 样本。** 每个种子调用 `BoltzmannMachine.sample()` 64 次，每次新建一个
  `SimulatedAnnealingOptimizer`。显式调度为
  `initial_temperature=2.0`、`alpha=0.95`、`cutoff_temperature=0.001`、
  `iterations_per_t=10`、`size_limit=16`。求解器返回的每一行都算一个样本，
  重复行保留（它们是真实概率质量）。求解器偶尔会返回少于 `size_limit` 的
  行数；每个种子的实际条数记录在 `n` 中。
* **校准与验证。** 能量尺度网格为
  `0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0`。校准使用求解器种子
  `1000, 2000, 3000`，在当次校准种子上选取平均总变差距离最低的尺度。留出
  验证使用求解器种子 `7000, 8000, 9000`，这些种子不参与选择。基线的
  `s = 1` 与所选尺度都在同一组验证种子上重新评估。
* **Gibbs 参考。** 对每个验证种子，在目标尺度调用 KPP 内的
  `BoltzmannMachine.gibbs_sample()`，使用 `num_steps=200`、
  `num_sample=4096`。这是不需要外部求解器的内置 CPU 参考路径；链仍然是
  有限步、随机初始化的，不构成混合性证明。

## 指标

记 `p` 为精确目标分布，`q` 为所有返回行（含重复）的经验频率。

| 指标 | 定义 | 目标值 |
|---|---|---|
| `coverage` | 至少出现一次的状态的精确概率质量：`sum_{q(s)>0} p(s)` | 1 |
| `tv` | 总变差距离 `0.5 * sum_s \|p(s) - q(s)\|` | 0 |
| `kl_p_q_smoothed` | 对每个状态计数加 `0.5` 后的 `KL(p || q)`；因为原始 `q` 会在未出现状态上为零，故显式报告该平滑方式 | 0 |
| `energy_bias` | `\|E_q[E] - E_p[E]\|`；JSON 中同时保留带符号的 `mean_energy` | 0 |
| `beta_eff` | 使其精确平均能量等于 `E_q[E]` 的逆温度 | 1 |

`coverage` 奖励找到有显著质量的状态，却不说明该状态被返回了多少次，因此
要与 `tv`、`energy_bias`、`beta_eff` 一起读。`beta_eff` 只匹配能量一阶矩，
不是完整分布拟合；例如 `beta_eff > 1` 表示采样池过度集中于低能态（过冷）。
选择尺度主要看 `tv`，因为它不依赖加性的 KL 平滑下限。

## 参考运行

以下是固定 CPU 模型上用默认 CLI 参数实际测得的值。每个数值是该划分三个种子
上的均值 ± 总体标准差。分别对检出后的 main 源码（`fa4bcc4`）与已安装的
KPP 0.4.0 发布版运行，所得 JSON 完全相同。

| 精确 256 态分布 | 平均能量 | 熵 | Top-16 质量 |
|---|---:|---:|---:|
| | -0.6403 | 4.9260 | 0.3356 |

校准（求解器种子 1000、2000、3000）：

| 能量尺度 | 覆盖质量 | TV | 能量偏差 | beta_eff |
|---:|---:|---:|---:|---:|
| 0.25 | 0.3553 ± 0.0056 | 0.6595 ± 0.0000 | 1.0267 ± 0.0057 | 2.448 ± 0.015 |
| 0.50 | 0.3703 ± 0.0090 | 0.6533 ± 0.0012 | 1.0134 ± 0.0017 | 2.414 ± 0.004 |
| 0.75 | 0.3874 ± 0.0128 | 0.6421 ± 0.0039 | 1.0052 ± 0.0024 | 2.394 ± 0.006 |
| 1.00 | 0.3977 ± 0.0059 | 0.6336 ± 0.0032 | 0.9962 ± 0.0018 | 2.372 ± 0.004 |
| 1.50 | 0.4270 ± 0.0043 | 0.6140 ± 0.0047 | 0.9837 ± 0.0019 | 2.342 ± 0.005 |
| 2.00 | 0.4857 ± 0.0044 | 0.5718 ± 0.0026 | 0.9577 ± 0.0018 | 2.282 ± 0.004 |
| 3.00 | 0.6354 ± 0.0153 | 0.4786 ± 0.0104 | 0.8791 ± 0.0101 | 2.118 ± 0.020 |

留出验证（求解器种子 7000、8000、9000）：

| 采样器 | 每种子样本数 | 覆盖质量 | TV | 能量偏差 | beta_eff |
|---|---:|---:|---:|---:|---:|
| 未缩放 SA（`s = 1`） | 1024 | 0.3916 ± 0.0084 | 0.6336 ± 0.0028 | 0.9963 ± 0.0007 | 2.372 ± 0.002 |
| 缩放 SA（`s = 3.00`，被选中） | 1018 ± 2 | 0.6467 ± 0.0125 | 0.4698 ± 0.0038 | 0.8705 ± 0.0022 | 2.101 ± 0.004 |
| KPP `gibbs_sample`（200 步） | 4096 | 0.9952 ± 0.0005 | 0.0871 ± 0.0021 | 0.0072 ± 0.0090 | 1.0057 ± 0.0090 |

在所选的尺度上，SA 有时一次返回不足请求的 16 行；所有实际返回行都保留并
记录在 `n` 中。把能量尺度从 1 调到 3 在这些种子上改善了所列全部指标，但
被选中的尺度位于测试网格的边界，而且缩放后的 SA 采样池仍明显比目标更冷
（`beta_eff ≈ 2.1`）。因此仅跨过 60% 覆盖率阈值并不等于采样器已匹配
玻尔兹曼分布。内置 Gibbs 参考在这个很小的模型上更接近目标；这不能说明它
在更大模型上仍如此，也不能说明同一 SA 调度在其他模型上最优。

## 文件

* `run_sampling_diagnostics.py`：模型构造、精确参考、指标、SA 校准、留出验证
  和 Gibbs 参考。
* 仓库根目录 `tests/test_bm_sampling_diagnostics.py`：检查 Hamiltonian 约定、
  能量缩放、指标边界情况、gauge 自旋解码、种子隔离和 Gibbs 可复现性的单元
  测试。

这些测试用脚本化的求解器替代实时 SA，因此不消耗求解额度。只运行本模块：
在仓库根目录执行 `python -m pytest tests/test_bm_sampling_diagnostics.py -q`。
