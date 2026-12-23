# KPP-Native Probabilistic Time-Series Forecasting

[中文](README_ZH.md)

This example extends KPP's `RestrictedBoltzmannMachine` into a conditional
Restricted Boltzmann Machine (CRBM) for four-horizon probabilistic hourly GPU
demand forecasting. It reads local business files in the customer 1.2.3 data
layout, fits condition standardization and the DDA-H residual codec on the
authoritative Train origins only, trains with KPP's energy-difference objective
and plain PyTorch SGD, and supports independent Gibbs or Kaiwu SA training and
prediction backends. It is a compact engineering example, not a production
model or a quantum-advantage claim.

## Installation and SDK boundary

Install KPP from the repository root:

```bash
python -m pip install .
```

KPP requires Python `>=3.10,<3.15` excluding `3.11.*` and `3.13.*` (Python
3.10, 3.12 or 3.14), plus its normal dependencies (NumPy, PyTorch, and the
`kaiwu` package). The local data loader directly uses pandas; install it in the
normal environment (`pandas` is normally resolved with Kaiwu SDK 1.4.4). The
SA backend uses the official `kaiwu.sampler.SimulatedAnnealingSampler` from
Kaiwu SDK 1.4.4 with the frozen research parameters. CIM is an optional,
explicit prediction path that requires an authorized SDK/account configuration
and project access. Importing the example or running its tests does not
construct a real solver, request a license, or submit a task. No Gibbs fallback
is performed when SA or CIM is selected but unavailable.

## Data directory and input format

Place local business files under `example/gpu_demand_forecasting/data/` (the
directory is git-ignored except for placeholders) or pass explicit paths:

- `data/raw/job_info_df.csv`: raw job table with columns `job_type`,
  `gpu_model`, `gpu_request`, `worker_num`, `submit_time` (seconds), and
  `duration` (seconds). Only `HP` rows enter the demand curves and condition
  features. Raw GPU labels `A10`, `A100-SXM4-80GB`, `A800-SXM4-80GB`,
  `GPU-series-1`, `GPU-series-2`, `H800` and short aliases `A10`, `A100`,
  `A800`, `GPU1`, `GPU2`, `H800` are mapped explicitly; unsupported or missing
  labels raise a clear error instead of producing a silent zero stream.
- `data/china_2024_calendar.csv`: columns `date` and `is_workday` (other
  calendar columns are accepted). Timestamps use anchor
  `2024-03-01 00:00:00`; hour `h` corresponds to `anchor + (h+1)` hours.
- `data/raw/node_info_df.csv` (optional): if supplied, columns `gpu_model`,
  `gpu_capacity_num`, `cpu_num`, `node_name` are validated for input
  completeness; the authoritative 1.2.3 target and Condition-R1 formulas use
  only the job and calendar files.

The loader uses pandas to read the local CSV files and builds hourly peak
active GCU demand with carry-in (HP jobs only) and submitted
GCU/count/end-of-hour active features for all six GPU streams. A complete real
dataset yields 4,417 hours × 6 streams. Missing files, malformed columns,
non-finite values, or unsupported labels raise explicit `DataError` messages.
Raw business files are read locally and never written by `run_demo.py`.

## Quick run

To keep local checks bounded, pass explicit limits; these flags produce a
clearly labeled reduced validation run, not the full research protocol:

```bash
cd example/gpu_demand_forecasting
python run_demo.py \
  --jobs-csv /path/to/job_info_df.csv \
  --calendar-csv /path/to/china_2024_calendar.csv \
  --gpu A100-P00 \
  --train-backend gibbs --predict-backend gibbs \
  --batch-size 2 --max-train-origins 4 --max-updates 1 --max-test-origins 2
```

If files are placed at the default `data/` paths, omit `--jobs-csv` and
`--calendar-csv`. `--calibrate` additionally fits QAC on `qac_fit` origins and
reports calibrated Assessment and Test metrics. QAC defaults to 1,000 Fit PITs;
for four horizons each Fit origin contributes four PITs, so the CLI calibration
default needs at least 250 Fit origins. The CLI intentionally exposes no
`min_fit_pits` option: smaller bounded QAC validation must use the Python API
with `CalibrationConfig(min_fit_pits=...)` explicitly lowered (for example 16
PITs with 4 Fit origins). The script prints test CRPS, MAE, PICP80, IS80, and
Width80 per horizon and overall. All forecasts are computed from the supplied
local business files.

Run tests from the repository root:

```bash
python -m pytest tests/test_gpu_demand_forecasting_example.py -v
```

## Training and prediction backends

Training and prediction backends are configured independently:

| Setting | Training backend | Prediction backend |
|---|---|---|
| `--train-backend gibbs --predict-backend gibbs` | CD-k conditional Gibbs | multi-chain conditional Gibbs |
| `--train-backend gibbs --predict-backend sa` | CD-k conditional Gibbs | 64 SA calls × 32 samples per origin |
| `--train-backend sa --predict-backend gibbs` | 1 SA call × 32 samples per condition | multi-chain conditional Gibbs |
| `--train-backend sa --predict-backend sa` | 1 SA call × 32 samples per condition | 64 SA calls × 32 samples per origin |

Frozen defaults match the customer 1.2.3 research protocol:

- Training: `k=5`, `epochs=10`, `batch_size=32`, `learning_rate=0.01`,
  `seed=42`, strategy `SA256_N32_VISIBLE_RB`, plain SGD (no momentum, weight
  decay, or gradient clipping).
- Gibbs prediction: 32 chains × 64 samples = 2,048 samples per origin, burn-in
  200, thinning 10.
- SA prediction: 64 calls × 32 samples = 2,048 samples per origin, with
  `SimulatedAnnealingSampler(initial_temperature=1.0, alpha=0.5,
  cutoff_temperature=0.50000000005, iterations_per_t=256, size_limit=32,
  process_num=32, flag_evolution_history=False, verbose=False,
  rand_seed=...)` and `solve(J, negtail_flip=False, sort_solutions=False)`.
  Duplicate samples are retained; no screening or deduplication occurs.

Explicit bounded validation options are `--max-updates`,
`--max-train-origins`, `--max-validation-origins`, `--max-qac-fit-origins`,
`--max-assessment-origins`, `--max-test-origins`, and
`--sa-prediction-calls`. They only select a deterministic origin subset or cap
updates/calls; scaler and codec fitting still use the complete Train range.
Result metadata labels reduced configurations. SA training seeds use the frozen
`sha256(namespace|gpu|strategy|T|step|condition_index|SA256_N32)` rule; SA
prediction seeds use `C5DD|SDK|SA|gpu|T..|I..|O..|C..`.

## Main configuration

`gpu_forecasting/config.py` is the single configuration source for GPU
profiles (`A10-P01`/`GPU2-P01` window 24, dimension 443; others window 12,
dimension 227), fixed 4-horizon × 7-bit DDA-H geometry, the frozen origin
partitions (Train 47–3086, Validation 3091–3748, QAC Fit 3091–3417, embargo
3418–3421, Assessment 3422–3748, Test 3753–4412), model options, training and
sampling defaults, and QAC settings. The default GPU is `A100-P00` (window 12,
condition dimension 227). Custom QAC partitions must satisfy
`assessment_start > fit_end + HORIZONS`, so every Assessment forecast origin
follows all Fit forecast targets; `DataConfig` rejects shorter isolation at
configuration construction before data loading, training, calibration, or
scoring. The default partition satisfies this requirement unchanged.

## Code structure

```text
example/gpu_demand_forecasting/
├── README.md, README_ZH.md
├── run_demo.py                    # real-data CLI and bounded/full orchestration
├── data/.gitignore, data/.gitkeep # local data placeholder and ignore rules
└── gpu_forecasting/
    ├── __init__.py
    ├── config.py                  # profiles, partitions, training/sampling/QAC configs
    ├── utils.py                   # DDA-H/Gray codec, PMF helpers, QAC calibration
    ├── data.py                    # raw CSV loader, Condition-R1, splits, anchors
    ├── model.py                   # ConditionalRBM(RestrictedBoltzmannMachine)
    ├── sampling.py                # Gibbs, KPP sampler decode, Kaiwu SA adapter/CIM
    ├── training.py                # Gibbs CD-k and SA Visible-RB training
    ├── forecasting.py             # decode samples, build PMFs, score forecasts
    └── metrics.py                 # CRPS, pinball, interval, coverage metrics
```

`ConditionalRBM` inherits KPP's parameter registration/device management,
unconditional energy, Ising conversion, and `sample(sampler)` gauge decoding.
Condition projections, conditional probability/free energy/objective,
conditional block Gibbs, Visible-RB training loops, data loading, forecasting,
codec/QAC utilities, and metrics are project code. QAC calibrates marginals
only and preserves existing physical atoms.

## Optional CIM prediction and boundaries

The following explicit CIM path reuses KPP's condition folding, Ising
conversion, and sampler decoding; substitute an authorized project and local
checkpoint directory. `wait=True` polls until completion; `wait=False` returns
before the remote task completes using the configured `interval`; `precision=8`
optionally wraps the solver with KPP's `PrecisionReducer`. This example does
not call CIM or any paid remote solver.

```python
from gpu_forecasting.data import build_series_condition
from gpu_forecasting.forecasting import decode_bits_to_demand
from gpu_forecasting.sampling import build_cim_sampler, sample_with_kpp_sampler
from run_demo import run_demo

result = run_demo(
    jobs_csv="data/raw/job_info_df.csv",
    calendar_csv="data/china_2024_calendar.csv",
    max_updates=1,
    train_limit=4,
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
# sample_with_kpp_sampler internally calls model.conditioned_rbm(condition).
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

SA/CIM authorization boundary: real SA execution requires an installed Kaiwu
SDK 1.4.4 and an authorized local execution environment; real CIM execution
requires an authorized SDK account, project, and network/checkpoint setup. This
example never submits a real CIM or paid remote task by default; tests use a
local deterministic fake solver for the SA contract and a fake CIM solver only
for the documented interface path. Solver dependencies and authorizations
remain the user's responsibility, and missing optional dependencies raise an
explicit error without falling back to Gibbs.

Boundaries: the public loader uses raw `Y[origin,gpu]` anchors for every split
and fits DDA-H from Train residuals; customer 1.2.3 frozen Train replay retains
its historical float32 inverse-anchor path for frozen checkpoints/codec
identity, so full frozen Train bitstrings are not expected to be byte-identical
without using the customer frozen entry. Condition features and raw targets
for the six streams match the authoritative 1.2.3 definitions. KPP's RBM Ising
matrix uses native float32 storage and `sample(sampler)` accepts gauge-equivalent
`aux=-1`, whereas the customer decoder requires `aux=+1`; core SA parameters,
seeds, sample retention, and decoding semantics are aligned, but random
trajectories are not claimed to be identical. Training verifies gradient and
single-step update equivalence, not full training-result equality. Real SA
execution requires installed Kaiwu SDK 1.4.4 and authorized local execution.
