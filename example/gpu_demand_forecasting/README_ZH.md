# 基于玻尔兹曼机的时序概率预测软件

**版本 1.2.3** · [English README](README.md)

本软件基于条件受限玻尔兹曼机（CRBM）、离散残差编码与 Ising/Gibbs 采样实现概率时序预测，并提供 Exact 有限状态诊断后端与边际分位数校准（QAC）。已完成的验证应用案例是六类 GPU 的四小时时距需求概率预测，关注概率精度、尾部风险、区间校准与联合分布风险，而不仅是单点预测。

客户交付包与 KPP 应用示例使用同一套标准软件源。客户资料包在 `results/frozen/` 提供冻结科研资产、在 `assets/` 提供编解码器；公开仓库应用示例不包含业务数据、模型权重、完整科研报告、大型科研资产、内部日志或 SDK 凭据/许可证。缺少必要资产时，命令会明确报告，不会伪造结果。

## 1. 项目作用与应用背景

- 面向小时级 GPU 需求，输出未来四个时距的概率分布预测；
- 以提交任务、历史需求与日历特征为条件，采用 DDA-H/Gray 残差编码；
- 提供 Gibbs CD-k、Exact 隐状态枚举（256 状态，仅作科研诊断）以及可选 Kaiwu Ising 模拟退火（SA）适配器；
- 使用 CRPS、Pinball、区间评分、覆盖率、尾部指标、联合 ES/VS 与配对圆形块 Bootstrap 进行评价；
- QAC 校准映射仅使用 Fit-3091..3417 拟合，Assessment-3422..3748 与 Historical Test-3753..4412 严格隔离；
- 随附等样本 Gibbs/SA 梯度公平性诊断代码，可在冻结参数快照上离线运行，不发起训练或 SDK 调用。

软件定位为基于玻尔兹曼机的时序概率预测方法，GPU 需求预测是实际完成验证的应用案例；不宣称已训练/验证其他时序数据集，不暗示已有通用生产部署或量子优势。

## 2. 核心算法与技术特点

- **条件 CRBM**：28 个可见二值单元（4 时距 × 7 位反射 Gray 码）、8 个隐层二值单元；条件维度为 443（W24 GPU）或 227（W12 GPU）。能量函数
  `E(v,h|c) = -A(c)^T v - B(c)^T h - v^T W h`，
  其中 `A(c)=a+Uc`、`B(c)=b+V c`；离散分布 CRPS 采用精确闭式。
- **DDA-H 残差编码**：每个时距 128 个需求感知物理残差状态，物理需求解码为 `max(0, anchor + centre)`，状态索引到反射 Gray 码；GPU1 冻结 `train_bits` 需经 binary→Gray 重映射。
- **采样后端**：Gibbs 推理（32 链 × 64 样本，含 burn-in 与 thinning）；Exact 隐状态枚举与共享隐状态 Exact-IID 联合抽样（诊断参考）；可选 SA（37 自旋，含 1 个固定 `+1` 辅助自旋；推理 64 次调用 × 32 样本/Origin，训练每条件 1 次调用 × 32 样本）。
- **Visible-RB**：`r = sigmoid(s W + B(c))`，`B(c)` 按条件维正确广播，对给定可见状态解析平均隐层。
- **QAC**：固定 11 节点 `(0,.01,.05,.10,.25,.50,.75,.90,.95,.99,1)`、固定收缩 0.50、端点固定、单调映射、只重新分配现有原子质量、保持支撑。离散随机化 PIT 严格区分 `F(y-)` 与 `F(y)`，并加入 64 ULP 浮点重合保护。
- **评价与综合指数**：P99 单项指数独立定义为 `100 / mean_g(P99 ratio_g)`，与 P90/P95/P99 综合上尾维度严格区分；四维综合指数先在每个维度对六 GPU 等权平均，再平均四维；Bootstrap 每次 replicate 采用相同聚合顺序（2000 次、块长 24、Seed 20261207），并分别报告直接样本估计、replicate 均值与 95% 区间。

## 3. 环境与依赖

- Python >= 3.10（记录参考环境：Python 3.10.12，Linux x86_64）；
- 核心依赖：NumPy、SciPy、pandas、PyYAML（版本见 `requirements.lock`）；
- 可选依赖：PyTorch >= 2.0（Residual LSTM、冻结 PyTorch 重放与梯度诊断）；Kaiwu SDK 1.4.4 与许可证不随包交付，实际使用需另行授权（版本参考 `requirements.client_sdk.lock`）。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m pip check
```

可选 PyTorch 功能可执行 `python -m pip install ".[lstm]"`。原生 Windows 不支持 `status`/账本文件锁（依赖 `fcntl`），建议 Linux 或 WSL2。

## 4. 快速开始

在本软件目录执行命令（程序带有默认路径，但建议显式指定以避免路径歧义）：

```bash
export GPU_FORECASTING_CONFIGS="$PWD/configs"
export GPU_FORECASTING_ASSETS="$PWD/assets"
export GPU_FORECASTING_RESULTS="$PWD/results"
gpu-forecast status
```

离线合成工程自检（不读取业务数据、不调用 SDK）：

```bash
python examples/offline_quickstart.py
```

客户资料包包含冻结结果时可运行：

```bash
gpu-forecast evaluate --execute
gpu-forecast reproduce --level aggregate
```

两份 JSON 报告应显示 `all_pass: true`；这些命令只重汇总冻结逐 Origin 评分并核对冻结 manifest SHA256，不重新运行模型，也不对原始预测重新评分。单元测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

依赖可选冻结科研资产或 PyTorch 的测试在环境缺少对应资产时会显式跳过。

## 5. 软件结构及核心模块

```
src/gpu_forecasting/
  crbm.py, encoding.py, data.py           # CRBM、DDA-H/Gray 编解码、数据入口
  samplers/                               # gibbs、exact、ising、kaiwu_sa
  training.py, frozen_training.py,
  full_training.py, training_protocol.py  # 训练、有界冻结重放与冻结协议
  forecasting.py, rescore.py, baselines.py # 预测解码、重评分与经典基线
  calibration.py, copula.py               # QAC 校准与可选历史 Copula
  metrics.py, evaluation.py               # 评分、综合指数与 Bootstrap
  gradient_diagnostics.py                 # 等样本 Gibbs/SA 梯度诊断
  sa_budget.py, sa_ledger.py,
  ledger_io.py, ledger_audit.py           # SA 预算合同、调用账本与行审计
  cli.py                                  # gpu-forecast 命令行入口
scripts/                                  # 入口包装、manifest 与公平性诊断脚本
configs/                                  # 算法与复现配置
assets/, data/, results/                  # 编解码器、数据合同与冻结证据
docs/                                     # 架构、分区、复现、环境、结果与限制
examples/                                 # 合成/离线示例
tests/                                    # 单元与回归测试
```

数学约定与模块详情见 `docs/ARCHITECTURE.md`、`docs/CODE_MAP.md`。

## 6. 训练、预测、评价与复现流程

| 命令 | 作用 | 默认行为 |
|---|---|---|
| `gpu-forecast status` | 查看版本、配置与 SDK 环境 | 离线 |
| `gpu-forecast train` | NumPy CRBM 训练（CD-k/Exact/SA 后端） | 仅计划 |
| `gpu-forecast predict` | 执行 Origin 预测并保存预测文件 | 仅计划；需 `--execute` |
| `gpu-forecast calibrate` | 由用户提供的 Fit PIT JSON 拟合 QAC | 仅计划；需 `--execute` |
| `gpu-forecast frozen-replay` | 最多 10 步冻结训练重放核验 | 需显式运行目录/参数 |
| `gpu-forecast full-train` | 正式 950 步训练协议 | 仅计划；需成本令牌与 `--execute` |
| `gpu-forecast evaluate` | 冻结表/manifest 核验与可选重评分 | 仅计划；需 `--execute` |
| `gpu-forecast reproduce` | `aggregate`、`rescore`、`representative`、`full` 层级 | 先输出计划，昂贵层级需门控 |

`aggregate` 从冻结逐 Origin 评分重汇总；`rescore` 需完整原始预测目录、manifest、标签、支撑与可选 QAC 映射；`representative`/`full` 在用户资产上执行算法，需显式 `--execute`，`full` 另需 `--i-understand-cost`。真实 SA 需 `--sa-provider real_sdk --allow-real-sdk`、持久 `--sa-ledger` 与 `--sa-budget-config`。所有新输出受保护并只能写入 `results/generated/`，冻结资产只读。完整命令与输入要求见 `docs/REPRODUCTION_GUIDE.md`。

## 7. 数据及模型资产要求

- 原始小时业务数据、模型权重、大型预测/情景归档、SDK wheels 与许可证默认不随包交付，详见 `data/README.md` 与 `assets/registry.json`；
- 六类 GPU 编解码器位于 `assets/codecs/<GPU>/DDA_H_V1.npz`（附 JSON 视图）；
- 客户资料包在 `results/frozen/` 提供冻结科研结果与 QAC 映射；
- 锚点语义：Validation/Fit/Assessment/Test 统一使用原始 `Y[origin,gpu]`；Train 冻结重放保留历史 float32 逆变换路径仅用于码本/检查点身份；
- 使用外部资产前请核对 manifest/registry 中的 SHA256；不得用 Validation/Test 重新拟合标准化、编码中心或 QAC 映射。

## 8. 实际验证范围及科研限制

本版本把已获认可的 P99 单项指数、Bootstrap 聚合顺序、QAC 锚点/ULP 保护及 Gibbs/SA 公平对照修正整合到统一标准软件 1.2.3。验证覆盖语法与代码质量检查、完整单元测试、独立环境安装、CLI 核心操作、冻结表重算、QAC 资产一致性、等样本梯度诊断复算与双渠道一致性；本轮未开展新模型训练、全量预测或真实 SA SDK 调用。完整边界见 `docs/LIMITATIONS.md`，报告保留的七项科研限制继续适用：

1. 未进行等样本完整重训练；等样本梯度诊断不建立统计等效性、等计算成本优势或完整重训练优势。历史 81.85% 梯度误差降幅仅作为 1 样本 Gibbs 与 32 样本 SA+Visible-RB 的配置对照保留。
2. Train 冻结重放保留历史 float32 逆变换锚点路径；所有评价/校准分区使用原始锚点。Validation 侧 Persistence/Exact Native 原子与联合验证情景已按原始锚点确定性重解码，当原子与观测离散重合时，边界指标（PICP80/覆盖率/Brier）可能变化，连续评分基本不变。
3. QAC 只校准边际分布，不建立联合分布；Bootstrap 不包含模型重训练或校准拟合不确定性。
4. Gibbs32 诊断采用 32 条独立 CD-5 链，未复现完整训练优化过程或逐条件平衡预热；等样本预算不等于等计算预算。
5. Validation-658 与 Historical-Test-660 均为历史已暴露冻结范围，不是新的未见测试；含 Fit 的完整 Validation 不能当作 QAC 样本外排名集。
6. 采样保真度仍有开放项（含 GPU1 完整 Test 保真度）；生产准入、量子优势与客户最终验收尚未建立。综合指数与联合评分均为描述性基准。

## 文档

- [架构与数学约定](docs/ARCHITECTURE.md)
- [数据格式、分区与泄漏防护](docs/DATA_AND_PARTITIONS.md)
- [复现指南](docs/REPRODUCTION_GUIDE.md)
- [环境说明](docs/ENVIRONMENT.md)
- [结果与冻结表](docs/RESULTS_AND_TABLES.md)
- [科研限制与验证范围](docs/LIMITATIONS.md)
- [源码索引](docs/CODE_MAP.md)
- [English README](README.md)
