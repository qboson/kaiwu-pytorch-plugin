# Boltzmann Machine-Based Probabilistic Time Series Forecasting

**Version 1.2.3** · [Chinese README](README_ZH.md)

This software implements probabilistic time-series forecasting based on
conditional Restricted Boltzmann Machines (CRBM), discrete residual encoding
and Ising/Gibbs sampling, with an exact finite-state diagnostic backend and
marginal quantile calibration (QAC).  The delivered application case is
four-hour-horizon GPU demand forecasting on six GPU types, where probabilistic
accuracy, tail behaviour, calibration and joint risk matter more than a single
point forecast.

The same standard software tree is used for the customer delivery package and
for the KPP application example.  The customer package includes frozen
scientific assets under `results/frozen/` and codec assets under `assets/`; the
public repository example does not include business data, model weights, the
full report, large research archives, internal logs or SDK credentials/licenses.
Commands requiring omitted assets report that explicitly.

## 1. What the project does

- Forecasts four-horizon probability distributions for hourly GPU demand.
- Uses a CRBM energy model conditioned on submitted workload, historical
  demand and calendar features, with DDA-H/Gray residual encoding.
- Provides Gibbs CD-k, exact hidden-state enumeration (256 states, diagnostic)
  and an optional Kaiwu Ising simulated-annealing (SA) adapter.
- Evaluates distributions with CRPS, pinball losses, interval scores, coverage,
  tail metrics, joint energy/variogram scores and paired circular block
  bootstrap.
- Applies QAC marginal calibration fitted strictly on Fit-3091..3417 and keeps
  Assessment-3422..3748 and Historical Test-3753..4412 isolated.
- Includes an offline equal-sample Gibbs/SA gradient-fairness diagnostic on
  frozen parameter snapshots (no training or SDK calls).

The method is presented as a Boltzmann-machine probabilistic forecasting
approach, with GPU demand forecasting as the validated application case.  No
claim is made that other datasets have been trained/validated, that a
production deployment is ready or that quantum advantage exists.

## 2. Algorithm and technical features

- **Conditional CRBM**: 28 visible binary units (4 horizons x 7 reflected Gray
  bits), 8 hidden binary units, condition vector length 443 (W24 GPUs) or 227
  (W12 GPUs).  Energy `E(v,h|c) = -A(c)^T v - B(c)^T h - v^T W h`, with
  `A(c)=a+Uc`, `B(c)=b+V c`; exact CRPS for discrete laws.
- **DDA-H residual codec**: discontinuous demand-aware 128-state residual grid
  per horizon; physical decode `max(0, anchor + centre)`; Gray code words;
  frozen GPU1 training bits require binary-to-Gray remapping.
- **Sampling**: Gibbs inference (32 chains x 64 samples after burn-in/thinning),
  Exact hidden enumeration and Exact-IID shared-hidden joint sampling for
  diagnostics, and optional SA (37 spins including one fixed auxiliary spin;
  64 calls x 32 samples per origin for inference; one call x 32 samples per
  condition for training).
- **Visible-RB**: `r = sigmoid(s W + B(c))` with per-condition broadcast of
  `B(c)`, analytic hidden expectation given visible states.
- **QAC**: fixed 11 nodes `(0,.01,.05,.10,.25,.50,.75,.90,.95,.99,1)`, fixed
  shrinkage 0.50, endpoints pinned, monotone map on existing atoms, support
  preserved.  Discrete randomized PIT uses strict `F(y-)`/`F(y)` definitions
  and a 64-ULP float64 coincidence guard.
- **Evaluation**: P99-only sensitivity index is `100 / mean_g(P99 ratio_g)`
  and is strictly separate from the P90/P95/P99 upper-tail dimension; the
  four-dimension composite index averages dimension ratios over six GPUs before
  averaging dimensions; block bootstrap (2000 replicates, block 24, seed
  20261207) applies the same aggregation order on every replicate and reports
  direct-sample estimate, replicate mean and 95% interval separately.

## 3. Requirements and installation

- Python >= 3.10 (recorded reference: Python 3.10.12, Linux x86_64).
- Core: NumPy, SciPy, pandas, PyYAML (see `requirements.lock`).
- Optional: PyTorch >= 2.0 (for Residual LSTM, frozen PyTorch replay and
  gradient diagnostics); Kaiwu SDK 1.4.4 and license are not included and
  require separate authorization (see `requirements.client_sdk.lock`).

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m pip check
```

For optional PyTorch features: `python -m pip install ".[lstm]"`.  Native
Windows is not supported for `status`/ledger locking (`fcntl`); use Linux or
WSL2.

## 4. Quick start

Run commands from the software directory (the package also has defaults, but
explicit environment variables avoid path ambiguity):

```bash
export GPU_FORECASTING_CONFIGS="$PWD/configs"
export GPU_FORECASTING_ASSETS="$PWD/assets"
export GPU_FORECASTING_RESULTS="$PWD/results"
gpu-forecast status
```

Offline synthetic engineering check (no business data/SDK):

```bash
python examples/offline_quickstart.py
```

If frozen results are present (customer delivery package):

```bash
gpu-forecast evaluate --execute
gpu-forecast reproduce --level aggregate
```

Both reports must show `all_pass: true`; they re-aggregate frozen per-origin
scores and verify the frozen manifest SHA256.  They do not re-run models or
score raw predictions.  Unit tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Tests requiring optional frozen research assets or PyTorch skip explicitly
when unavailable.

## 5. Software structure and core modules

```
src/gpu_forecasting/
  crbm.py, encoding.py, data.py           # model, DDA-H/Gray codec, data entry
  samplers/                               # gibbs, exact, ising, kaiwu_sa
  training.py, frozen_training.py,
  full_training.py, training_protocol.py  # training, bounded replay and frozen protocol
  forecasting.py, rescore.py, baselines.py # prediction, rescoring and baselines
  calibration.py, copula.py               # QAC calibration and optional Copula
  metrics.py, evaluation.py               # scoring, composite index, bootstrap
  gradient_diagnostics.py                 # equal-sample Gibbs/SA diagnostic
  sa_budget.py, sa_ledger.py,
  ledger_io.py, ledger_audit.py           # SA budget contract, ledger and row audit
  cli.py                                  # gpu-forecast entry point
scripts/                                  # CLI wrappers, manifest/fairness utilities
configs/                                  # explicit algorithm/reproduction configs
assets/, data/, results/                  # codecs, data contracts, frozen evidence
docs/                                     # architecture, partitions, reproduction,
                                          # environment, results, limitations
examples/                                 # synthetic/offline examples
tests/                                    # unit and regression tests
```

See `docs/ARCHITECTURE.md` and `docs/CODE_MAP.md` for mathematical
conventions and module details.

## 6. Training, prediction, evaluation and reproduction

| Command | Purpose | Default |
|---|---|---|
| `gpu-forecast status` | Environment, version, config and SDK state | Offline |
| `gpu-forecast train` | NumPy CRBM training (CD-k/Exact/SA backend) | Plan only |
| `gpu-forecast predict` | Origin prediction bundles | Plan only; `--execute` required |
| `gpu-forecast calibrate` | Fit QAC from user-provided Fit PIT JSON | Plan only; `--execute` required |
| `gpu-forecast frozen-replay` | Bounded <=10-step frozen training replay | Explicit run dir/execute flags |
| `gpu-forecast full-train` | Formal 950-update training protocol | Plan only; cost token/execute required |
| `gpu-forecast evaluate` | Frozen table/manifest checks and optional rescoring | Plan only; `--execute` required |
| `gpu-forecast reproduce` | `aggregate`, `rescore`, `representative`, `full` levels | Plan output; expensive levels gated |

`reproduce --level aggregate` re-aggregates frozen per-origin scores.
`rescore` re-scores raw per-origin predictions with manifest, labels, support
and optional QAC maps.  `representative` and `full` execute algorithms on user
assets and require explicit `--execute`; `full` additionally requires
`--i-understand-cost`.  Real SA requires `--sa-provider real_sdk --allow-real-sdk`,
a persistent `--sa-ledger` and `--sa-budget-config`.  All generated outputs are
guarded to `results/generated/`; frozen assets are read-only.  Full command
reference and input requirements are in `docs/REPRODUCTION_GUIDE.md`.

## 7. Data and model asset requirements

- Raw hourly business data, training weights, large prediction/scenario
  archives, SDK wheels and licenses are not included by default; see
  `data/README.md` and `assets/registry.json`.
- Six GPU codecs are in `assets/codecs/<GPU>/DDA_H_V1.npz` (with JSON views).
- Frozen scientific results and QAC maps are in `results/frozen/` for the
  customer delivery package.
- Anchor semantics: Validation/Fit/Assessment/Test use raw
  `Y[origin,gpu]`; Train frozen replay retains the historical float32 inverse
  path solely for codec/checkpoint identity.
- Verify SHA256 identities (manifest/registry) before using external assets;
  never refit standardisation/codec/QAC on Validation or Test.

## 8. Validation scope and scientific limitations

This release integrates the accepted P99-only, bootstrap, QAC-anchor/ULP and
Gibbs/SA fairness corrections into one standard software version.  Validation
covers syntax/style checks, unit tests, clean-environment installation, CLI
operations, frozen table recomputation, QAC asset consistency, targeted
fairness reproduction and dual-channel parity; no new model training, full
prediction or real SA SDK call is performed.  See `docs/LIMITATIONS.md` for the
full boundaries.  Key limitations preserved in the report:

1. No equal-sample full retraining; equal-sample gradient diagnostics do not
   establish statistical equivalence, equal-compute advantage or
   full-retraining advantage.  The historical 81.85% gradient reduction is only
   a configuration contrast (1-sample Gibbs vs 32-sample SA+Visible-RB).
2. Train frozen replay retains the historical float32 inverse anchor; all
   evaluation/calibration partitions use raw anchors.  Validation-side
   Persistence/Exact native laws and joint validation scenarios were
   deterministically re-decoded with raw anchors; boundary indicators can shift
   where atoms coincide with observed demand, while continuous scores are
   essentially invariant.
3. QAC calibrates marginals only; QAC joint distribution is not established
   and bootstrap intervals do not include retraining/calibration-fit
   uncertainty.
4. The Gibbs32 diagnostic uses 32 independent CD-5 chains without full
   training-optimiser or equilibrium burn-in reproduction; equal samples are
   not an equal-compute budget.
5. Validation-658 and Historical-Test-660 are historically exposed and frozen,
   not new unseen tests; Fit-inclusive Validation is not an out-of-sample QAC
   ranking set.
6. Sampling fidelity has open items (including GPU1 full Test fidelity);
   production admission, quantum advantage and customer final acceptance are
   not established.  Composite and joint scores are descriptive benchmarks.

## Documentation

- [Architecture and mathematical conventions](docs/ARCHITECTURE.md)
- [Data format, partitions and leakage protection](docs/DATA_AND_PARTITIONS.md)
- [Reproduction guide](docs/REPRODUCTION_GUIDE.md)
- [Environment notes](docs/ENVIRONMENT.md)
- [Results and tables](docs/RESULTS_AND_TABLES.md)
- [Limitations and validation scope](docs/LIMITATIONS.md)
- [Source code map](docs/CODE_MAP.md)
- [Chinese README](README_ZH.md)
