# KPP 原生概率时序预测示例

本示例直接继承 KPP 的 `RestrictedBoltzmannMachine` 构建条件受限玻尔兹曼机（CRBM），并在合成的 GPU 需求序列上演示四时距概率预测。它是可运行的软件与方法示例，不代表真实 GPU 预测性能，也不构成量子优势结论。

## 快速开始

先在仓库正常环境中安装 KPP：

```bash
# 在仓库根目录执行
python -m pip install .
```

然后运行完整合成流程：

```bash
cd example/gpu_demand_forecasting
python run_demo.py
python run_demo.py --calibrate
```

示例会生成合成小时级数据，仅在训练起点上拟合条件标准化器和 DDA-H 残差编码器，使用 KPP 能量差目标训练 `ConditionalRBM`，通过条件 Gibbs 采样生成预测分布，解码物理需求并输出 CRPS、MAE、80% 区间覆盖率/区间分数与区间宽度；同时给出极简 Persistence 残差基线。指标均为合成测试集上的真实计算，不要求 CRBM 在该演示数据上优于 Persistence。

自动测试位于仓库顶层测试流程：

```bash
# 在仓库根目录执行
python -m pytest tests/test_gpu_demand_forecasting_example.py -v
```

### 依赖与许可证边界

- 需要 Python 3.10+ 以及 KPP 仓库声明的依赖（NumPy、PyTorch、`kaiwu` 包）。由于 KPP 公共包导入需要 `kaiwu` 包，即使默认 Gibbs 流程不需要许可证或求解器调用，也必须正常安装 `kaiwu` 包。
- 默认 `run_demo.py` 与自动测试不需要客户数据、预训练权重、Kaiwu 许可证、网络访问或付费求解器调用。
- 真实 Kaiwu SA/CIM 需要已安装的 SDK 以及该求解器要求的账号、许可证、项目或本地配置；只有用户显式构造并传入 sampler 时才会尝试调用。
- 本示例不包含 ETS、LSTM 等历史对照体系以及冻结资产/科研审计系统。

## 示例流程

1. `config.py` 是 GPU profile、窗口、条件维度（`18 * window + 11`）、模型维度、因果训练/验证/测试时间划分及默认超参数的唯一来源；默认演示使用 `A100-P00`（窗口 12、条件维度 227）。
2. `data.py` 生成合成 GPU 需求/工作负载小时数组并构造 Condition-R1 条件。标准化器和 DDA-H 编码器仅在训练集拟合；验证集仅用于可选校准拟合，测试集仅用于最终报告。
3. `encoding.py` 构造四时距 DDA-H 残差网格，将物理状态码映射为 7 位反射 Gray 码，并按 `max(0, anchor + centre)` 解码物理需求。
4. `model.py` 实现 `ConditionalRBM(RestrictedBoltzmannMachine)`。
5. `training.py` 使用 CD-k 条件 Gibbs 与 Visible-RB 隐层期望，通过 KPP `objective` 与 `torch.optim.SGD` 更新参数。
6. `sampling.py` 提供训练与预测共用的唯一条件块 Gibbs 实现，以及可选的 KPP sampler 接入。
7. `forecasting.py` 解码样本、构造各时距经验 PMF（合并 clamp 后重复的物理原子）并计算基础评价。
8. `metrics.py` 提供基础 CRPS/Pinball/区间/覆盖指标；`calibration.py` 提供可选精简 QAC 边际校准；`baselines.py` 提供极简 Persistence 基线。

## 如何继承并复用 KPP

`ConditionalRBM` 直接继承 `kaiwu.torch_plugin.RestrictedBoltzmannMachine`：

- KPP 负责参数注册 `quadratic_coef`（`W`，`[V,H]`）与 `linear_bias`（`[a,b]`，`[V+H]`）、设备同步、参数裁剪、基础能量计算、Ising 转换和自旋解码。
- 子类仅增加条件投影 `visible_condition_coef`（`U`，`[V,C]`）与 `hidden_condition_coef`（`V`，`[H,C]`）以及少量条件方法。
- 能量约定：

  ```text
  E(v, h | c) = -A(c)^T v - B(c)^T h - v^T W h
  A(c) = a + U c,   B(c) = b + V c
  ```

  `condition=None` 时，`forward`、`get_hidden`、`get_visible` 与 `objective` 直接委托 KPP 父类；条件可批量 `[B,C]` 或由 `[1,C]` 广播。
- `get_hidden(..., condition=c, bernoulli=False)` 返回截断的完整状态 `[v, h_prob]`，作为 Visible-RB 固定统计量。训练前对正负相位隐层条件期望均 detach，再调用 `model.objective(...)`，因此 autograd 只通过模型参数求导，不把条件期望自身的参数导数混入统计量更新。
- `conditioned_rbm(condition)` 将 `A(c)`、`B(c)` 折叠为冻结的 KPP `RestrictedBoltzmannMachine`，从而由 KPP 原生 `get_ising_matrix()` 与 `sample(sampler)` 完成 Ising 构造和辅助自旋解码；示例不再重复实现 Ising 矩阵或自旋解码。
- 不使用 KPP 全连接 `BoltzmannMachine.gibbs_sample`：该接口逐节点更新且不能接受外部连续条件。二部条件块 Gibbs 只在 `sampling.py` 维护一套。

## 可选 Kaiwu SA/CIM 接入

默认路径不会导入求解器或请求许可证。显式使用 Kaiwu 求解器时，可按 KPP 接口接入：

```python
from gpu_forecasting.sampling import build_kaiwu_sampler, sample_with_kpp_sampler

sampler = build_kaiwu_sampler("sa", size_limit=16)  # 显式外部求解器
states = sample_with_kpp_sampler(model, condition, sampler)
visible_bits = states[:, :model.num_visible]
```

`build_kaiwu_sampler("cim", save_dir="/path/to/cache", precision=8)` 为最小 CIM 接入入口，需要已安装 Kaiwu SDK 及对应许可证/项目配置。外部 sampler 的调用预算与访问控制由调用方负责。fake sampler 测试仅验证 KPP 的 `get_ising_matrix`/`solve` 合同与 gauge 解码，不等同于真实 SA/CIM 采样质量验收；优化器返回的状态只标记为来自所传 sampler，不宣称已经验证为严格玻尔兹曼样本。

## 适用范围与限制

- 默认合成 Gibbs 流程由配置 seed 确定，仅使用 CPU/NumPy/PyTorch，不复现历史冻结随机轨迹或历史 GPU 预测结果。
- DDA-H 编码器要求训练残差有足够负/正支撑以容纳固定尾部状态；合成生成器满足该范围，否则 `construct_ddah` 会明确报错。
- QAC 仅校准各时距的边际分布，只在已有物理原子上重分配质量，不定义联合分布；离散 PIT 的浮点重合容差用于吸收解码原子与观测之间 ULP 级舍入差异。
- `ConditionalRBM.exact_marginal_gray` 是小隐藏层诊断（`2**H` 状态，`H=8` 时为 256），不是默认预测后端。
- 合成指标仅用于验证软件流程与方法正确性，不构成真实 GPU 需求预测性能、生产就绪或量子优势证据。
