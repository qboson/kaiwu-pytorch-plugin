# GPU scheduler examples

English | [中文](README_ZH.md) · Run from the repository root after [installation](../../README.md).

Schedule high-priority (HP) and preemptible (Spot) jobs on a GPU cluster. Given a snapshot, the scheduler uses a local QUBO to select Spot evictions and placements together. Your cluster manager applies the returned actions.

Run `python -m pip install .` at the KPP repository root. All three examples default to `kaiwu_sa` (activated Kaiwu SDK).

The [simulator/](simulator/) subdirectory is a discrete-event GPU cluster simulator built for these examples. It handles clock progression, job arrivals and completions, preemption rollback, atomic commits, checkpoints and independent action audits so `simulation.py` and `production_replay.py` can exercise `GPUScheduler` end to end without a live cluster.

| Goal | Command | Expected result |
|---|---|---|
| Inspect one decision | `python example/gpu_scheduler/quickstart.py` | Evict the lower-loss Spot job and start an eight-GPU HP job |
| Replay custom CSV traces | `python example/gpu_scheduler/simulation.py --nodes nodes.csv --jobs jobs.csv` | Replay your own cluster trace (omit flags to run the minimal template under `samples/`) |
| Replay production trace | `python example/gpu_scheduler/production_replay.py --data <dir> --output <out>` | Replay a month-long production trace with `kaiwu_sa` and audit |

## Schedule one round in Python

A Spot job occupies four GPUs on an eight-GPU node. A new HP job needs the entire node.

```python
from kaiwu.torch_plugin.gpu_scheduler import GPUScheduler, JobState, NodeState

scheduler = GPUScheduler()  # defaults to kaiwu_sa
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

Expect an eviction of `spot` and a placement of one `hp` worker on `n0`.

| Input or output | Meaning |
|---|---|
| `NodeState` | Node ID, GPU model and total capacity. Use strings such as `"0.5"` for fractional GPUs |
| `JobState` | Job ID, GPU model, `HP` or `Spot`, worker count and GPUs per worker. Jobs default to waiting |
| `placement` | Node IDs mapped to running worker counts. `unsaved_progress` measures ticks lost on eviction |
| `now` / `revision` | Current tick and structural revision of the snapshot. The default is one tick per second |
| `action.evictions` / `action.starts` | Whole jobs to evict and proposed starts. Each `pods` entry pairs a node ID with a worker count |

Reuse the scheduler for successive rounds on the same cluster. Check the revision and action expiry before applying a decision. Reschedule if the state changed. Pass updated nodes and jobs to the next round. Inspect `decision.reason` and `decision.hp_missing` for unserved HP jobs.

## Node sizes

Each snapshot uses the largest physical node capacity per GPU model as its full-node size. In a pool of four- and eight-GPU nodes, only the eight-GPU nodes count toward whole-node protection. Placement still respects each node's actual capacity. Two four-GPU workers can run on separate nodes, while one eight-GPU worker needs a single eight-GPU node.

For small clusters, the default reserves may cover the entire pool. This example sets all three reserves to zero while keeping cooldowns, eviction history and HP completion active.

```python
from kaiwu.torch_plugin.gpu_scheduler import GPUScheduler, GuardrailConfig, SchedulerConfig

guards = GuardrailConfig(
    headroom_base_gpus=0,           # Base headroom in GPUs
    clean_node_reserve=0,           # Number of empty full-size nodes to reserve
    whole_spot_min_no_hp_nodes=0,   # Whole-node Spot needs more HP-free nodes than this
)
scheduler = GPUScheduler(config=SchedulerConfig(guardrails=guards))
```

## Configuration and migration

The main settings are `mode`, `seed`, `ticks_per_second`, the three reserves above and `catalog.max_binary_variables`. The latter limits local QUBO variables. CIM checks the spin limit after precision adaptation. Timing modes, fixed-work replay, guard activation, relocation policy and CIM platform options remain configurable.

Stage budgets, objective weights, enumeration limits, SA parameters and two guard thresholds are fixed. The full replay record from `to_dict()` includes these values. JSON input may omit fixed fields or specify their defaults. Other values raise an error. Omit fixed fields in Python constructors.

Archived JSON may include `catalog.max_waiting_spot=100000` and `solver.cim_precision_step=4`. Only these legacy values are accepted. New exports omit both fields. Every eligible waiting Spot in the selected pool now enters candidate generation. Queues above 100,000 may require more time and memory. The QUBO variable limit still applies after candidate generation.

Import public names from `kaiwu.torch_plugin.gpu_scheduler`. Follow a round through `scheduler.py`, `preprocess.py`, `modeling.py`, `solver.py` and `postprocess.py`. Internal module paths have changed. Precision analysis tools live in `kaiwu.torch_plugin.optimization.qubo`. Resume old checkpoints with their original code version and use a fresh output directory for new runs.

## Solvers and deadlines

`GPUScheduler()` defaults to `kaiwu_sa`, which requires an activated Kaiwu SDK. `kaiwu_cim` also requires hardware access and may consume platform quota. The default budget applies to solving. Use `schedule(..., budget_ms=500)` to budget the whole round. A submitted hardware request may outlive the budget. Check the expiry before applying an action.

For direct solving, replace `KaiwuSASolver` and `CIMSolverAdapter` with `IsingSolver("sa")` and `IsingSolver("cim")`. Both use `solve(model, context) -> SolverResult`. Custom implementations passed to `GPUScheduler(solver=...)` follow the same `SolverPort` contract. Read the initial candidate from `model.reference_bits` and the budget and seed from `context`. The scheduler has retired `greedy` and `local_search`. Choose an available backend explicitly when migrating old configurations.

For direct calls to `make_scheduler`, set `SchedulerConfig(mode=...)` instead of passing `mode` separately. Pass `hold_objective` when constructing `QUBOScheduler` directly. Successful QUBO selections report `source="qubo"` even for custom solvers. See `decision.diagnostics["backend"]` for the solver name.

Use [SchedulerConfig](../../src/kaiwu/torch_plugin/gpu_scheduler/config.py) to tune the scheduler. For a tiny simulation, pass `SchedulerConfig(guardrails=GuardrailConfig.disabled())`.

## Use your own data

`simulation.py` is the entry point for replaying custom GPU node and job CSV traces. Follow the schema templates [samples/nodes.csv](samples/nodes.csv) and [samples/jobs.csv](samples/jobs.csv), using a single GPU model per run.

```bash
python example/gpu_scheduler/simulation.py --nodes nodes.csv --jobs jobs.csv --max-ticks 1000
```

Omit `--nodes` and `--jobs` to verify the format with the bundled three-job template (`summary.completed_jobs` equal to 3).

- Give each node a unique `node_name`, matching `gpu_model` and total `gpu_capacity_num`.
- Give each job a unique `job_name`. Set `gpu_request` per worker, `worker_num` for the gang, and `job_type` to `HP` or `Spot`. Use seconds for `submit_time` and `duration`. Only the simulator sees durations.
- The bundled template disables admission guardrails automatically. For tiny custom clusters, add `--disable-guardrails`. Compare `completed_jobs` with `total_jobs` to check whether the trace finished before the time limit.

For warmup, drain and checkpoints, run `python example/gpu_scheduler/simulation.py window --help`. See the [worked example in Chinese](LONG_RUN_ZH.md).

## Production trace replay

This replay needs two external CSV files passed via `--data <dir>` plus the opening snapshot bundled in this repository:

- **External (`--data <dir>`)**: Download `node_info_df.csv` and `job_info_df.csv` (~23 MB, not bundled in Git) from [cluster-trace-v2026-spot-gpu](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-spot-gpu) into `<dir>`. No renaming is required (`nodes.csv` / `jobs.csv` are also accepted).
- **Bundled (`samples/production_opening.json`)**: The frozen August 1, 2024 carry-in snapshot (813 running HP jobs occupying 2,519 GPUs across 432 eight-GPU nodes) is shipped at [samples/production_opening.json](samples/production_opening.json) and loaded automatically.

The script uses `kaiwu_sa` with `relax_fragment_limit_on_move=True`, `seed=7` and `PYTHONHASHSEED=7`.

```bash
python example/gpu_scheduler/production_replay.py --data <dir> --output artifacts/production-replay
```

Create `STOP` inside `--output` to pause at a checkpoint. Remove `STOP` and pass `--resume` with the same directory to continue. Completed runs verify recorded actions via `replay_run` and print the summary and audit JSON.
