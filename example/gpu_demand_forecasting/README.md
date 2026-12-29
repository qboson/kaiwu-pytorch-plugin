# KPP-Native Probabilistic Time-Series Forecasting

[中文](README_ZH.md)

This example extends KPP's `RestrictedBoltzmannMachine` into a conditional
Restricted Boltzmann Machine (CRBM) for four-horizon probabilistic hourly GPU
demand forecasting. It reads local job and calendar CSV files, fits condition
standardization and the DDA-H residual codec on Train origins only, trains with
KPP's energy-difference objective and plain PyTorch SGD, and supports
independent Gibbs or Kaiwu SA training and prediction backends. It is a
compact engineering example, not a production model or a quantum-advantage
claim.

## Installation and SDK boundary

Install KPP from the repository root:

```bash
python -m pip install .
python -m pip install pandas pytest
```

KPP requires Python `>=3.10,<3.15` excluding `3.11.*` and `3.13.*` (Python
3.10, 3.12 or 3.14), plus its normal dependencies (NumPy, PyTorch, and the
`kaiwu` package). The local data loader directly uses pandas; install it in the
normal environment (`pandas` is also commonly resolved alongside Kaiwu SDK
1.4.4 or may be installed separately as shown above). The SA backend uses the
official `kaiwu.sampler.SimulatedAnnealingSampler` from Kaiwu SDK 1.4.4 with
the documented reference parameters and passes it directly to KPP's
`sample(sampler)` path. CIM is an optional,
explicit prediction path that requires an authorized SDK/account configuration
and project access. Importing the example or running its tests does not
construct a real solver, request a license, or submit a task. No Gibbs fallback
is performed when SA or CIM is selected but unavailable.

## Data directory and input format

### 1. Download the source data

Use the official [Alibaba Cluster Trace — cluster-trace-v2026-spot-gpu](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/README.md). In the full KPP checkout, enter `example/gpu_demand_forecasting/` and create `data/raw/`. Open the file pages below and choose **Download raw file** (not the HTML page). Keep the filenames unchanged.

| File | Download | Destination (relative to example) | Required? |
|---|---|---|---|
| Job table | [job_info_df.csv](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/job_info_df.csv) | `data/raw/job_info_df.csv` | Yes |
| Node table | [node_info_df.csv](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-spot-gpu/node_info_df.csv) | `data/raw/node_info_df.csv` | Optional; validated only if supplied |
| Calendar | Generate below | `data/china_2024_calendar.csv` | Yes |

### 2. Generate the auxiliary calendar

The calendar is not business data. The example maps relative seconds to the 2024-03-01 anchor (not the original trace collection date) and uses a workday flag as a condition feature. Following the [official 2024 holiday schedule](https://app.www.gov.cn/govdata/gov/202310/25/508678/article.html), ordinary weekdays and adjustment workdays are marked 1; weekends and holidays are marked 0 unless designated adjustment workdays. From the example directory, run the following command (or paste the Python
statements into `python` and exit). It uses only the standard library and
creates 185 daily records (2024-03-01 through 2024-09-01 inclusive).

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

### 3. Check the local files

```text
data/
├── raw/
│   ├── job_info_df.csv
│   └── node_info_df.csv  # optional
└── china_2024_calendar.csv
```

The `data/` directory and its subdirectories are not bundled; create `data/raw/` yourself before downloading (for example `mkdir -p data/raw` from the example directory). The example's `.gitignore` ignores local data, calendar files, and run/model outputs, so downloaded files remain untracked. No pretrained weights, preprocessing assets or historical forecasts are needed: the program builds features and trains from the CSV files. The optional node table is not loaded automatically; append `--node-info-csv data/raw/node_info_df.csv` to the run command to validate it.

### 4. Input schema and processing rules

Place local business files under `example/gpu_demand_forecasting/data/`
(create it if needed; local data and outputs are git-ignored) or pass explicit
paths:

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
  completeness; the target and Condition-R1 formulas use only the job and
  calendar files.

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
  --jobs-csv data/raw/job_info_df.csv \
  --calendar-csv data/china_2024_calendar.csv \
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

## Example tests and validation

The dedicated test file is `tests/test_gpu_demand_forecasting_example.py` and is
run from the repository root with the command above. It contains 28 test
functions covering:

| Category | Main checks |
|---|---|
| Configuration and data | GPU profiles, fixed geometry, raw CSV, peak demand, carry-in jobs, high-priority filtering, labels, missing files, optional node information, Train-only scaling, anchors, splits and explicit limits |
| Encoding and metrics | Minimum DDA-H support and invalid boundaries, Gray round trips, PMF helpers and basic metrics |
| QAC | Fit/Assessment target-hour isolation, monotone maps, PIT atom coincidence, probability mass and roundoff boundaries |
| CRBM and KPP | Inheritance, parameter registration, energy, conditional probabilities, broadcasting, Visible-RB gradients, one-step SGD, Ising conversion and gauge decoding |
| Sampling and training | Gibbs stationarity and reproducibility, Exact versus brute force, SA seeds, direct official-sampler contract, KPP gauge decoding, sample order/duplicates, SA negative-phase update versus manual reference, missing-SDK rejection without fallback, CIM interface contract |
| Forecasting and integration | Gibbs/SA prediction shapes, call counts, samples and metadata, all four backend combinations and QAC flow, CLI defaults and seeds, error handling, public tree and README hygiene, SDK signatures |

Local validation records 28 dedicated tests passing and repository-wide
CI-style tests at 359 passed, 29 skipped, 2 deselected and 0 failed. These are
not remote GitHub CI results. Dedicated tests use small deterministic fixtures
and local test doubles for external solvers; they do not require local business
data or remote solver jobs. Bounded local validation exercised the official
Kaiwu 1.4.4 SA sampler in 17 attempted calls (16 successful, 1 harness-script
failure; 512 returned samples) within a 24-call budget, including paired checks
of native float32 versus float64 matrices and `negtail_flip=True` versus
`False`; real CIM remains unvalidated.
The standalone source archive preserves repository-relative paths
(`example/gpu_demand_forecasting/` and `tests/test_gpu_demand_forecasting_example.py`)
but omits the KPP framework and is not itself a runnable installation.

## Training and prediction backends

Training and prediction backends are configured independently:

| Setting | Training backend | Prediction backend |
|---|---|---|
| `--train-backend gibbs --predict-backend gibbs` | CD-k conditional Gibbs | multi-chain conditional Gibbs |
| `--train-backend gibbs --predict-backend sa` | CD-k conditional Gibbs | 64 SA calls × 32 samples per origin |
| `--train-backend sa --predict-backend gibbs` | 1 SA call × 32 samples per condition | multi-chain conditional Gibbs |
| `--train-backend sa --predict-backend sa` | 1 SA call × 32 samples per condition | 64 SA calls × 32 samples per origin |

Reference defaults follow the documented research protocol:

- Training: `k=5`, `epochs=10`, `batch_size=32`, `learning_rate=0.01`,
  `seed=42`, strategy `SA256_N32_VISIBLE_RB`, plain SGD (no momentum, weight
  decay, or gradient clipping).
- Gibbs prediction: 32 chains × 64 samples = 2,048 samples per origin, burn-in
  200, thinning 10.
- SA prediction: 64 calls × 32 samples = 2,048 samples per origin. Each call
  constructs a fresh official `SimulatedAnnealingSampler` with
  `initial_temperature=1.0`, `alpha=0.5`,
  `cutoff_temperature=0.50000000005`, `iterations_per_t=256`, `size_limit=32`,
  `process_num=32`, `flag_evolution_history=False`, `verbose=False`, and an
  explicit `rand_seed=...`, then passes it to KPP's
  `conditioned_rbm.sample(sampler)`, which calls `solve(J)` with the SDK
  defaults (`negtail_flip=True`, `sort_solutions=False`). Duplicate samples are
  retained; no screening or deduplication occurs.

Explicit bounded validation options are `--max-updates`,
`--max-train-origins`, `--max-validation-origins`, `--max-qac-fit-origins`,
`--max-assessment-origins`, `--max-test-origins`, and
`--sa-prediction-calls`. They only select a deterministic origin subset or cap
updates/calls; scaler and codec fitting still use the complete Train range.
Result metadata labels reduced configurations. SA training seeds use the documented
`sha256(namespace|gpu|strategy|T|step|condition_index|SA256_N32)` rule; SA
prediction seeds use `C5DD|SDK|SA|gpu|T..|I..|O..|C..`.

## Main configuration

`gpu_forecasting/config.py` is the single configuration source for GPU
profiles (`A10-P01`/`GPU2-P01` window 24, dimension 443; others window 12,
dimension 227), fixed 4-horizon × 7-bit DDA-H geometry, the origin partitions
(Train 47–3086, Validation 3091–3748, QAC Fit 3091–3417, embargo 3418–3421,
Assessment 3422–3748, Test 3753–4412), model options, training and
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
├── .gitignore                     # ignores local data/ and run/model outputs
├── run_demo.py                    # real-data CLI and bounded/full orchestration
└── gpu_forecasting/
    ├── __init__.py
    ├── config.py                  # profiles, partitions, training/sampling/QAC configs
    ├── utils.py                   # DDA-H/Gray codec, PMF helpers, QAC calibration
    ├── data.py                    # raw CSV loader, Condition-R1, splits, anchors
    ├── model.py                   # ConditionalRBM(RestrictedBoltzmannMachine)
    ├── sampling.py                # Gibbs, KPP sampler decode, official Kaiwu SA/CIM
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
and fits DDA-H from Train residuals. A fixed reference Train replay path may
retain a historical float32 inverse-anchor path for fixed checkpoint/codec
identity, so full Train bitstrings are not expected to be byte-identical
without using that entry. Condition features and raw targets for the six
streams match the documented data definitions. KPP's RBM Ising matrix uses
native float32 storage and `sample(sampler)` accepts gauge-equivalent
`aux=-1`, whereas a strict reference decoder requires `aux=+1`. The SA backend
passes the official sampler directly to KPP's `sample(sampler)`, so the SDK
call uses its default `negtail_flip=True`; paired local checks on the same
model, condition, Ising values, and seed showed identical raw spins and decoded
states for `negtail_flip=True` versus `False` and for float32 versus float64
matrices, while KPP's gauge decoder preserves globally flipped rows. Core SA
parameters, seeds, sample retention, and decoding semantics are aligned, but
random trajectories are not claimed to be identical across other
configurations. Training verifies gradient and single-step update equivalence,
not full training-result equality. Real SA execution requires installed Kaiwu
SDK 1.4.4 and authorized local execution.
