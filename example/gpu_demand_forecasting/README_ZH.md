# KPP 原生概率时序预测示例

[English](README.md)

本示例直接继承 KPP 的 `RestrictedBoltzmannMachine` 构建条件受限玻尔兹曼机（CRBM），用于四时距小时级 GPU 需求概率预测。程序读取本地作业表与日历 CSV，仅在 Train 起报点上拟合条件标准化器和 DDA-H 残差编码器，使用 KPP 能量差目标与普通 PyTorch SGD 训练，并支持相互独立的 Gibbs 或 Kaiwu SA 训练/预测后端。本示例是精简工程示例，不代表生产就绪或量子优势结论。

## 安装与 SDK 边界

先在仓库根目录安装 KPP：

```bash
python -m pip install .
python -m pip install pandas pytest
```

KPP 要求 Python `>=3.10,<3.15`，排除 `3.11.*` 与 `3.13.*`（即 3.10、3.12 或 3.14），并需要正常依赖（NumPy、PyTorch 与 `kaiwu` 包）。本地数据加载器直接使用 `pandas`，需在正常运行环境中安装（常随 Kaiwu SDK 1.4.4 环境一起解析，也可按上方命令单独安装）。SA 后端使用 Kaiwu SDK 1.4.4 的官方 `kaiwu.sampler.SimulatedAnnealingSampler` 及文档记录的参考参数，并直接传入 KPP 的 `sample(sampler)` 路径；CIM 是显式可选预测路径，需要已授权的 SDK/账号配置与项目访问权限。导入示例或运行自动测试不会构造真实求解器、请求许可证或提交任务。选择 SA 或 CIM 但依赖不可用时不会回退到 Gibbs。

## 数据目录与输入格式

### 1. 下载原始数据

数据来自 [Alibaba Cluster Trace — cluster-trace-v2026-spot-gpu](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/README.md)。请在完整 KPP 仓库中进入 `example/gpu_demand_forecasting/`，创建 `data/raw/` 目录。打开下列官方文件页面，使用 **Download raw file** 下载 CSV（不要保存网页 HTML），保持文件名不变。

| 文件 | 下载地址 | 保存位置（相对应用目录） | 必需性 |
|---|---|---|---|
| 作业表 | [job_info_df.csv](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/job_info_df.csv) | `data/raw/job_info_df.csv` | 必需 |
| 节点表 | [node_info_df.csv](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/node_info_df.csv) | `data/raw/node_info_df.csv` | 可选，仅显式传入时校验 |
| 日历表 | 按下方代码生成 | `data/china_2024_calendar.csv` | 必需 |

### 2. 生成辅助日历

日历不是业务数据。示例将相对秒数映射到 2024-03-01 时间锚点（并非原始采集日期），使用工作日标志作为条件特征。按[国务院2024年节假日安排](https://app.www.gov.cn/govdata/gov/202310/25/508678/article.html)，普通工作日为 1、周末及放假日为 0、调休上班日为 1。在应用目录下运行以下命令（也可将 Python 语句粘贴到 `python` 解释器执行后退出）。仅使用标准库，生成 185 条日期记录（2024-03-01 至 2024-09-01，含首尾）。

```bash
python - <<'PY'
from datetime import date, timedelta
from pathlib import Path
import csv

start, end = date(2024, 3, 1), date(2024, 9, 1)
holidays = {date(2024, 4, d) for d in (4, 5, 6)}
holidays.update(date(2024, 5, d) for d in range(1, 6))
holidays.add(date(2024, 6, 10))
adjustments = {date(2024, 4, 7), date(2024, 4, 28), date(2024, 5, 11)}
path = Path("data/china_2024_calendar.csv")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["date", "is_workday"])
    day = start
    while day <= end:
        writer.writerow([day.isoformat(), int(day in adjustments or
                         (day.weekday() < 5 and day not in holidays))])
        day += timedelta(days=1)
print(path)
PY
```

### 3. 检查本地文件

```text
data/
├── raw/
│   ├── job_info_df.csv
│   └── node_info_df.csv  # 可选
└── china_2024_calendar.csv
```

`data/` 目录及其子目录不随示例提供；请先自行创建 `data/raw/`（例如在应用目录运行 `mkdir -p data/raw`）再下载数据。应用根目录的 `.gitignore` 会忽略本地数据、日历与运行/模型输出，下载文件不会进入版本控制。无需下载模型权重、预处理资产或历史预测结果；程序从 CSV 构建特征并训练模型。节点表不自动读取，如需校验，在运行命令中追加 `--node-info-csv data/raw/node_info_df.csv`。

### 4. 输入字段与处理规则

将本地业务文件放在 `example/gpu_demand_forecasting/data/`（如不存在请自行创建；本地数据与输出已由 Git 忽略），或显式传入路径：

- `data/raw/job_info_df.csv`：原始作业表，需含 `job_type`、`gpu_model`、`gpu_request`、`worker_num`、`submit_time`（秒）与 `duration`（秒）。仅 `HP` 行进入需求曲线与条件特征。原始 GPU 标签 `A10`、`A100-SXM4-80GB`、`A800-SXM4-80GB`、`GPU-series-1`、`GPU-series-2`、`H800` 与短别名 `A10`、`A100`、`A800`、`GPU1`、`GPU2`、`H800` 采用显式映射；不支持或缺失的标签会明确报错，不再静默生成全零曲线。
- `data/china_2024_calendar.csv`：需含 `date` 与 `is_workday`（可含其他日历列）。时间锚点为 `2024-03-01 00:00:00`，小时 `h` 对应 `anchor + (h+1)` 小时。
- `data/raw/node_info_df.csv`（可选）：如提供，则按 `gpu_model`、`gpu_capacity_num`、`cpu_num`、`node_name` 校核输入完整性；目标与 Condition-R1 公式只使用作业表和日历文件。

加载器使用 `pandas` 读取本地 CSV，为六类 GPU 生成带 carry-in 的小时峰值活跃 GCU 需求，以及每小时提交 GCU、提交数量和小时末活跃 GCU 特征。完整真实数据为 4,417 小时 × 6 类 GPU。文件缺失、列结构错误、非有限值或不支持标签都会给出明确的 `DataError`。原始业务文件仅在本地读取，`run_demo.py` 不写入原始或派生业务数据。

## 快速运行

为便于本地快速核验，可显式传入限制参数；这些参数构成带明确标记的缩减验证运行，不代表完整科研协议：

```bash
cd example/gpu_demand_forecasting
python run_demo.py \
  --jobs-csv data/raw/job_info_df.csv \
  --calendar-csv data/china_2024_calendar.csv \
  --gpu A100-P00 \
  --train-backend gibbs --predict-backend gibbs \
  --batch-size 2 --max-train-origins 4 --max-updates 1 --max-test-origins 2
```

如果文件已放在默认 `data/` 路径，可省略 `--jobs-csv` 与 `--calendar-csv`。`--calibrate` 会在 `qac_fit` 起报点上拟合 QAC，并报告校准后的 Assessment 与 Test 指标。QAC 默认使用 1,000 个 Fit PIT；四时距下每个 Fit 起报点贡献 4 个 PIT，因此 CLI 默认校准路径至少需要 250 个 Fit 起报点。CLI 不提供 `min_fit_pits` 参数；更小的有界 QAC 验证必须通过 Python API 显式调低 `CalibrationConfig(min_fit_pits=...)`（例如 4 个 Fit 起报点对应 16 个 PIT）。脚本输出各时距及总体的 Test CRPS、MAE、PICP80、IS80 与 Width80；所有预测均来自所提供本地业务文件。

在仓库根目录运行测试：

```bash
python -m pytest tests/test_gpu_demand_forecasting_example.py -v
```

## 专项测试与验证

专项测试文件为 `tests/test_gpu_demand_forecasting_example.py`，在仓库根目录使用上方命令运行。测试文件包含 28 个测试函数，覆盖以下内容：

| 测试类别 | 主要验证内容 |
|---|---|
| 配置与数据 | GPU profile、固定几何、原始 CSV、峰值需求、跨窗口作业、高优先级过滤、设备标签、缺失文件、可选节点信息、Train-only 标准化、锚点、划分及缩减参数 |
| 编解码与评价 | DDA-H 最小支撑及非法边界、Gray 往返、PMF 处理、基础指标 |
| QAC | Fit/Assessment 目标小时隔离、单调映射、PIT 原子重合、概率质量及浮点舍入边界 |
| CRBM 与 KPP | 继承及参数注册、能量与条件概率、广播、Visible-RB 梯度及 SGD 单步、Ising 转换及 gauge 解码 |
| 采样与训练 | Gibbs 稳态及复现性、Exact 与穷举对照、SA 种子、官方采样器直接调用合同、KPP gauge 解码、样本顺序与重复样本保留、SA 负相与手工更新对照、缺 SDK 时不回退、CIM 接口合同 |
| 预测与集成 | Gibbs/SA 预测形状、调用次数、样本与元数据、四种训练预测组合及 QAC 流程、CLI 默认值与种子、错误处理、公开目录与 README 卫生及 SDK 签名 |

本地验证记录：专项测试 28 项通过；全仓库 CI 风格测试 359 项通过、29 项跳过、2 项排除、0 项失败。这不是远端 GitHub CI 的结果。专项测试使用小型确定性数据夹具及本地伪外部求解器，不需要本地业务数据或真实远程求解任务。另有有界本地验证调用官方 Kaiwu 1.4.4 SA 采样器：在 24 次调用预算内共尝试 17 次（16 次成功、1 次封装脚本失败，返回 512 个样本），包含原生 float32 与 float64 矩阵及 `negtail_flip=True` 与 `False` 的配对核对；真实 CIM 尚未验证。独立源码包保留仓库相对路径（`example/gpu_demand_forecasting/` 与 `tests/test_gpu_demand_forecasting_example.py`），但不包含完整 KPP 框架，本身不是可独立运行的安装包。

## 训练与预测后端

训练与预测后端相互独立配置：

| 配置 | 训练后端 | 预测后端 |
|---|---|---|
| `--train-backend gibbs --predict-backend gibbs` | CD-k 条件 Gibbs | 多链条件 Gibbs |
| `--train-backend gibbs --predict-backend sa` | CD-k 条件 Gibbs | 每 origin 64 次 SA 调用 × 32 样本 |
| `--train-backend sa --predict-backend gibbs` | 每 condition 1 次 SA 调用 × 32 样本 | 多链条件 Gibbs |
| `--train-backend sa --predict-backend sa` | 每 condition 1 次 SA 调用 × 32 样本 | 每 origin 64 次 SA 调用 × 32 样本 |

参考默认值遵循文档记录的科研协议：

- 训练：`k=5`、`epochs=10`、`batch_size=32`、`learning_rate=0.01`、`seed=42`、策略 `SA256_N32_VISIBLE_RB`，使用普通 SGD（无动量、权重衰减或梯度裁剪）。
- Gibbs 预测：32 链 × 64 样本 = 每 origin 2,048 个样本，burn-in 200，thinning 10。
- SA 预测：64 次调用 × 32 样本 = 每 origin 2,048 个样本。每次调用均独立构造官方 `SimulatedAnnealingSampler(initial_temperature=1.0, alpha=0.5, cutoff_temperature=0.50000000005, iterations_per_t=256, size_limit=32, process_num=32, flag_evolution_history=False, verbose=False, rand_seed=...)`，并传入 KPP 的 `conditioned_rbm.sample(sampler)`，由 KPP 调用 `solve(J)`（使用 SDK 默认值 `negtail_flip=True`、`sort_solutions=False`）。保留重复样本，不做筛选或去重。

显式缩减验证参数包括 `--max-updates`、`--max-train-origins`、`--max-validation-origins`、`--max-qac-fit-origins`、`--max-assessment-origins`、`--max-test-origins` 与 `--sa-prediction-calls`。它们只选择确定性的起报点子集或限制更新/调用次数；标准化器与编码器仍在完整 Train 范围上拟合。结果元数据会标记缩减配置。SA 训练种子使用文档记录的规则 `sha256(namespace|gpu|strategy|T|step|condition_index|SA256_N32)`；SA 预测种子使用 `C5DD|SDK|SA|gpu|T..|I..|O..|C..`。

## 主要配置

`gpu_forecasting/config.py` 是唯一配置来源：GPU profile（`A10-P01`/`GPU2-P01` 窗口 24、维度 443；其余窗口 12、维度 227）、固定 4 时距 × 7 位 DDA-H 几何、起报点划分（Train 47–3086、Validation 3091–3748、QAC Fit 3091–3417、embargo 3418–3421、Assessment 3422–3748、Test 3753–4412）、模型选项、训练/采样默认值与 QAC 设置均在此维护。默认 GPU 为 `A100-P00`（窗口 12、条件维度 227）。合法自定义 QAC 划分必须满足 `assessment_start > fit_end + HORIZONS`，确保所有 Assessment 预测起报点都位于全部 Fit 预测目标之后；`DataConfig` 会在配置构造阶段直接拒绝隔离不足的划分，不进入数据加载、训练、校准或评分。默认划分保持不变并满足该约束。

## 代码结构

```text
example/gpu_demand_forecasting/
├── README.md, README_ZH.md
├── .gitignore                     # 忽略本地 data/ 与运行/模型输出
├── run_demo.py                    # 真实数据 CLI 与有界/完整流程编排
└── gpu_forecasting/
    ├── __init__.py
    ├── config.py                  # profile、划分与训练/采样/QAC 配置
    ├── utils.py                   # DDA-H/Gray 编解码、PMF 通用处理、QAC
    ├── data.py                    # 原始 CSV 加载、Condition-R1、划分与锚点
    ├── model.py                   # ConditionalRBM(RestrictedBoltzmannMachine)
    ├── sampling.py                # Gibbs、KPP sampler 解码、官方 Kaiwu SA 与 CIM
    ├── training.py                # Gibbs CD-k 与 SA Visible-RB 训练
    ├── forecasting.py             # 样本解码、PMF 构造与预测评分
    └── metrics.py                 # CRPS、Pinball、区间与覆盖率指标
```

`ConditionalRBM` 复用 KPP 的参数注册/设备管理、无条件能量、Ising 转换与 `sample(sampler)` 自旋解码。条件投影、条件概率/自由能/目标函数、条件块 Gibbs、Visible-RB 训练循环、数据加载、预测、编解码/QAC 工具及指标均为本项目代码。QAC 仅校准边际分布并保留已有物理原子。

## 可选 CIM 预测与边界说明

以下显式 CIM 路径复用 KPP 的条件折叠、Ising 转换与采样器解码；请替换为已授权项目与本地 checkpoint 目录。`wait=True` 轮询等待完成；`wait=False` 按配置的 `interval` 在远程任务完成前返回；`precision=8` 可选地用 KPP `PrecisionReducer` 包装求解器。本示例不会调用 CIM 或任何付费远程求解器。

```python
from gpu_forecasting.data import build_series_condition
from gpu_forecasting.forecasting import decode_bits_to_demand
from gpu_forecasting.sampling import build_cim_sampler, sample_with_kpp_sampler
from run_demo import run_demo

result = run_demo(
    jobs_csv="data/raw/job_info_df.csv",
    calendar_csv="data/china_2024_calendar.csv",
    max_updates=1,
    train_limit=32,
    test_limit=1,
    verbose=False,
)
model = result["model"]
prepared = result["prepared"]
origin = int(prepared.test.origins[0])
raw_condition = build_series_condition(
    prepared.series, origin, prepared.profile.window
)
condition = prepared.preprocessor.transform(raw_condition)
anchor = float(
    prepared.series.target[origin, prepared.series.gpu_order.index(prepared.profile.name)]
)
# sample_with_kpp_sampler 内部调用 model.conditioned_rbm(condition)。
sampler = build_cim_sampler(
    task_name="gpu_demand_forecast",
    wait=True,
    interval=6,
    project_no="<your-project-id>",
    save_dir="/path/to/kaiwu-cache",
    precision=8,
)
states = sample_with_kpp_sampler(model, condition, sampler)
decoded = decode_bits_to_demand(
    states[:, : model.num_visible], prepared.codec, anchor
)
print(decoded["values"].shape)
```

SA/CIM 依赖与授权边界：真实 SA 执行需要已安装 Kaiwu SDK 1.4.4 与已授权的本地运行环境；真实 CIM 执行还需要已授权的 SDK 账号、项目与网络/checkpoint 配置。本示例默认不会提交真实 CIM 或付费远程任务；测试对 SA 合同使用本地确定性伪求解器，对文档中的 CIM 路径仅使用伪 CIM 求解器验证接口。求解器依赖与授权由用户环境负责；缺少可选依赖时明确报错，不回退到 Gibbs。

边界说明：公开加载器所有划分均使用原始 `Y[origin,gpu]` 锚点，并在 Train 残差上拟合 DDA-H。固定参考 Train 重放路径可能保留历史 float32 逆变换锚点以维持固定检查点/码本身份，因此未使用该入口时，不宣称完整 Train 位串逐字节一致。六类 GPU 的原始目标与条件特征与文档记录的数据定义一致。KPP RBM 的 Ising 矩阵使用原生 float32 存储，且 `sample(sampler)` 接受 gauge 等价的 `aux=-1`，严格参考 decoder 要求 `aux=+1`。SA 后端将官方采样器直接传入 KPP 的 `sample(sampler)`，因此 SDK 调用采用默认值 `negtail_flip=True`；在相同模型、条件、Ising 数值与种子下的本地配对核对显示，`negtail_flip=True` 与 `False` 以及 float32 与 float64 矩阵均产生相同的原始自旋与解码状态，同时 KPP 的 gauge 解码可保持全局翻转行所对应的状态。核心 SA 参数、种子、重复样本保留与解码语义一致，但不宣称其他配置下随机轨迹完全相同。训练验证的是梯度与单步更新等价，不等同于完整训练结果一致。真实 SA 执行需要已安装 Kaiwu SDK 1.4.4 与本地合法运行环境。
