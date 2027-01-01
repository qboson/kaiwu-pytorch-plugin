# GPU 调度示例

[English](README.md) | 中文 · 从仓库根目录运行，安装步骤见[首页](../../README_ZH.md)。

为高优先级（HP）和可抢占（Spot）任务分配 GPU。调度器接收当前集群快照，用局部 QUBO 联合选择要驱逐的 Spot 任务和新启动任务的落点。调用方负责执行动作。

在 KPP 根目录运行 `python -m pip install .`。三个示例默认均使用 `kaiwu_sa`（需激活 Kaiwu SDK）。

[simulator/](simulator/) 是为这些示例实现的离散事件 GPU 集群仿真环境，负责时钟推进、任务到达与完成、抢占回滚、原子提交、断点续跑以及独立的动作审计，使 `simulation.py` 和 `production_replay.py` 能在没有真实集群的情况下完整驱动 `GPUScheduler`。

| 目标 | 命令 | 结果 |
|---|---|---|
| 看一次抢占决策 | `python example/gpu_scheduler/quickstart.py` | 驱逐损失较小的 Spot，启动 8 卡 HP |
| 用自己的数据仿真 | `python example/gpu_scheduler/simulation.py --nodes nodes.csv --jobs jobs.csv` | 回放自定义 CSV 轨迹（省略参数则跑 `samples/` 下的最小模板） |
| 长窗生产轨迹回放 | `python example/gpu_scheduler/production_replay.py --data <dir> --output <out>` | 用 `kaiwu_sa` 回放整月生产轨迹并审计 |

## 在 Python 中调度一轮

一台 8 卡机器上已有一个占 4 卡的 Spot 任务。新到的 HP 任务需要整台机器。

```python
from kaiwu.torch_plugin.gpu_scheduler import GPUScheduler, JobState, NodeState

scheduler = GPUScheduler()  # 默认 kaiwu_sa
nodes = [NodeState("n0", "A100", 8)]
jobs = [
    JobState("spot", "A100", "Spot", 1, 4, status="RUNNING",
             placement={"n0": 1}, unsaved_progress=10),
    JobState("hp", "A100", "HP", 1, 8, submit_at=100),
]

decision = scheduler.schedule(nodes=nodes, jobs=jobs, now=100, revision=1)
print(decision.action.evictions)
print([(p.task_id, p.pods) for p in decision.action.starts])
```

预期驱逐 `spot`，在 `n0` 上启动 `hp` 的 1 个 worker。

| 参数或结果 | 含义 |
|---|---|
| `NodeState` | 节点 ID、GPU 型号、总卡数。分数卡可写成 `"0.5"` |
| `JobState` | 任务 ID、GPU 型号、`HP` 或 `Spot`、worker 数、每个 worker 的用卡量。默认为等待中 |
| `placement` | 运行中任务的节点 ID 到 worker 数的映射。`unsaved_progress` 表示驱逐会损失的进度，单位为 tick |
| `now` / `revision` | 当前时刻与快照结构版本。默认每秒 1 tick |
| `action.evictions` / `action.starts` | 需要整体驱逐的任务 ID 和启动方案。`pods` 中每项为节点 ID 与 worker 数 |

同一集群连续调度时复用 `scheduler`。执行前核对快照版本和动作有效期，状态变化后重新调度。下一轮传入更新后的节点和任务。`decision.reason` 和 `decision.hp_missing` 可用于排查未启动的 HP 任务。

## 节点规格

每轮按 GPU 型号取节点总容量的最大值作为整机规格，空闲卡数不影响规格。同型号的 4 卡与 8 卡节点混用时，整机保护只统计 8 卡节点，放置仍按各节点实际容量校验。两个各需 4 卡的 worker 可分开放置，一个 8 卡 worker 则必须独占 8 卡节点。

小集群需要根据池规模调整 `GuardrailConfig`。默认的 GPU 留白和整机预留可能占满一个小池。以下示例将三项预留设为零，仍保留冷却、驱逐历史和 HP 补排。

```python
from kaiwu.torch_plugin.gpu_scheduler import GPUScheduler, GuardrailConfig, SchedulerConfig

guards = GuardrailConfig(
    headroom_base_gpus=0,           # 基础留白的 GPU 张数
    clean_node_reserve=0,           # 预留的空整机台数
    whole_spot_min_no_hp_nodes=0,   # 整机 Spot 准入要求无 HP 整机数大于此值
)
scheduler = GPUScheduler(config=SchedulerConfig(guardrails=guards))
```

## 配置和源码迁移

常用配置包括 `mode`、`seed`、`ticks_per_second`、以上三个预留参数及 `catalog.max_binary_variables`。后者限制局部 QUBO 变量数，CIM 精度适配后另行检查硬件自旋上限。计时模式、离线固定工作量、护栏开关、重定位限制和 CIM 平台设置仍可配置。

阶段预算、目标权重、候选枚举上限、退火参数和两项经验阈值已固定。`to_dict()` 仍会导出所有生效值。加载 JSON 时可以省略固定字段，也可以保留与默认值相同的字段。不同的值会报错。使用 Python 构造配置时请省略固定字段。

旧 JSON 可保留 `catalog.max_waiting_spot=100000` 和 `solver.cim_precision_step=4`，这两个字段只接受历史默认值，新配置不再导出它们。选定资源池内所有符合准入条件的等待中 Spot 均参与候选生成，超过十万项时可能增加耗时和内存用量。生成候选后仍会限制 QUBO 变量数。

对外调用从 `kaiwu.torch_plugin.gpu_scheduler` 导入。源码依次阅读 `scheduler.py`、`preprocess.py`、`modeling.py`、`solver.py`、`postprocess.py`。内部模块导入路径已变更，精度分析工具位于 `kaiwu.torch_plugin.optimization.qubo`。旧回放请使用创建检查点的源码版本续跑，新版本请使用新的输出目录。

## 求解器与时间预算

`GPUScheduler()` 默认调用 `kaiwu_sa`，需要激活 Kaiwu SDK。`kaiwu_cim` 还需要真机访问权限，可能消耗平台额度。默认预算仅限制求解阶段。要限制整轮调度，可传入 `schedule(..., budget_ms=500)`。已提交的硬件请求可能持续到返回，调用方仍须核对动作的有效期。

直接求解时，将 `KaiwuSASolver` 和 `CIMSolverAdapter` 分别换成 `IsingSolver("sa")` 和 `IsingSolver("cim")`。两者统一调用 `solve(model, context) -> SolverResult`。传给 `GPUScheduler(solver=...)` 的自定义求解器也遵循这个 `SolverPort` 接口，从 `model.reference_bits` 读取初始解，从 `context` 读取预算和种子。调度器已移除 `greedy` 和 `local_search`，旧配置需显式选择可用的后端。

直接调用 `make_scheduler` 时，请在 `SchedulerConfig(mode=...)` 中指定后端。直接构造 `QUBOScheduler` 时需传入 `hold_objective`。包括自定义求解器在内，成功选出的 QUBO 动作统一使用 `source="qubo"`，具体后端见 `decision.diagnostics["backend"]`。

用 [SchedulerConfig](../../src/kaiwu/torch_plugin/gpu_scheduler/config.py) 调整参数。小集群模拟可以使用 `SchedulerConfig(guardrails=GuardrailConfig.disabled())`。

## 用自己的数据仿真

`simulation.py` 用于回放用户自备的 GPU 节点与任务 CSV 轨迹。参照模板 [samples/nodes.csv](samples/nodes.csv) 和 [samples/jobs.csv](samples/jobs.csv) 准备数据，每次选用一种 GPU 型号。

```bash
python example/gpu_scheduler/simulation.py --nodes nodes.csv --jobs jobs.csv --max-ticks 1000
```

省略 `--nodes` 和 `--jobs` 可直接用内置的 3 任务最小模板验证格式（`summary.completed_jobs` 为 3）。

- 节点表的 `node_name` 唯一，`gpu_model` 对应任务所需型号，`gpu_capacity_num` 是总卡数。
- 任务表的 `job_name` 唯一，`gpu_request` 是每个 worker 的卡数，`worker_num` 是 worker 数，`job_type` 填 `HP` 或 `Spot`。`submit_time` 和 `duration` 用秒，执行时长仅供仿真器使用。
- 内置最小模板自动关闭准入护栏。自备小集群可加 `--disable-guardrails`。到达时钟上限可能仍有未完成任务，先比较 `completed_jobs` 和 `total_jobs`。

需要预热、排空或断点恢复时，使用 [`simulation.py window`](LONG_RUN_ZH.md)。

## 长窗生产轨迹回放

该回放需要两份通过 `--data <dir>` 传入的外部公开 CSV，以及本仓库内置的开局快照：

- **外部下载（`--data <dir>`）**：从阿里公开集群轨迹仓库 [cluster-trace-v2026-spot-gpu](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu) 下载 `node_info_df.csv` 和 `job_info_df.csv`（共约 23 MB，未放进 Git 仓库）放到 `<dir>`，无需重命名（也兼容 `nodes.csv` / `jobs.csv`）。
- **仓库内置（`samples/production_opening.json`）**：2024 年 8 月 1 日的冻结开局快照（432 台 8 卡节点上 813 个在跑 HP 任务，共占 2,519 张 GPU）已放在 [samples/production_opening.json](samples/production_opening.json)，运行时自动加载。

脚本固定使用 `kaiwu_sa`、`relax_fragment_limit_on_move=True`、`seed=7`、`PYTHONHASHSEED=7`。

```bash
python example/gpu_scheduler/production_replay.py --data <dir> --output artifacts/production-replay
```

在输出目录创建 `STOP` 可于检查点安全暂停；移走 `STOP` 后加 `--resume` 即可续跑。完整运行结束后自动执行 `replay_run` 动作审计并输出摘要与审计 JSON。
