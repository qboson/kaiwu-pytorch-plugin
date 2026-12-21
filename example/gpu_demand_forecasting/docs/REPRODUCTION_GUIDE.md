# Reproduction guide

## 1. Environment and install

From the software directory:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m pip check
```

Core dependencies are NumPy, SciPy, pandas and PyYAML.  Optional PyTorch is
needed for Residual LSTM, frozen PyTorch replay and gradient diagnostics; the
Kaiwu SDK and license are not included.

When running from the source/delivery tree, point the CLI explicitly at the
local directories:

```bash
export GPU_FORECASTING_CONFIGS="$PWD/configs"
export GPU_FORECASTING_ASSETS="$PWD/assets"
export GPU_FORECASTING_RESULTS="$PWD/results"
gpu-forecast status
```

All commands default to plan-only mode and do not start expensive compute.
Outputs under the results root must be written to `results/generated/`; frozen
assets and `assets/` are read-only.

## 2. Frozen aggregation checks

```bash
gpu-forecast evaluate --execute
gpu-forecast reproduce --level aggregate
```

Both commands re-aggregate frozen per-origin scores, recompute TABLE-01/02/03/
04/08/10 and the direct-sample J of TABLE-05, verify manifest SHA256 identity
and write JSON reports under `results/generated/`.  Expected gate status is
`all_pass=true`.  This is frozen-score re-aggregation, not raw-prediction
rescoring or algorithm re-execution.

Optional examples:

```bash
python examples/offline_quickstart.py
python examples/frozen_recheck.py
python examples/frozen_data_entry.py
```

## 3. Reproduction levels

| Level | What it does | Required inputs |
|---|---|---|
| `aggregate` | Re-aggregates frozen per-origin scores | Delivered frozen files |
| `rescore` | Re-scores raw per-origin predictions | Complete prediction directory, manifest, labels, support and optional QAC maps |
| `representative` | Runs algorithm on a small origin subset | Matching bundle, model and codec; `--execute` |
| `full` | Runs a whole partition | Complete inputs, cost confirmation and explicit authorization |

Examples for explicit user-supplied paths (placeholders must be set by the user;
never copy unresolved paths):

```bash
gpu-forecast reproduce --level rescore --execute \
  --predictions "${PREDICTIONS:?}" --labels "${LABELS:?}" \
  --prediction-manifest "${PREDICTION_MANIFEST:?}" \
  --support "${SUPPORT:?}" --high-threshold "${HIGH_THRESHOLD:?}" \
  --out results/generated/rescore

gpu-forecast reproduce --level representative --execute \
  --data "${BUNDLE:?}" --model "${MODEL:?}" --codec "${CODEC:?}" \
  --gpu A100-P00 --backend gibbs --seed 42 --training-seed 42 \
  --max-origins 2 --out results/generated/representative
```

For rescoring, `gpu-forecast` checks the prediction manifest schema, per-file
SHA256 and origin coverage, sample budget, label identity and optional QAC map
identity.  A partial rescore is explicitly labelled `PARTIAL_EXPLICIT`; it is
never reported as full coverage.  Missing manifest, tampered files, duplicate
origins and wrong sample counts fail explicitly.

## 4. Training and SA gates

`gpu-forecast train` uses the NumPy CRBM path; `gpu-forecast frozen-replay`
replays at most 10 frozen steps for identity checks; `gpu-forecast full-train`
is the formal 950-update protocol (default plan-only).  Real execution requires
`--execute`, the cost confirmation token and explicit model/data assets:

```bash
gpu-forecast full-train --gpu A100-P00 --strategy gibbs --seed 42
```

Real SA additionally requires `--sa-provider real_sdk --allow-real-sdk`, a
persistent `--sa-ledger` and a `--sa-budget-config`; never call the real SDK
without separate authorization.  `full-train` and `predict` with real SA use
different budget categories and seed namespaces.

## 5. QAC calibration

Frozen QAC maps are under `results/frozen/EXP-06/`.  To fit from user-provided
Fit PIT JSON containing `f_less` and `jump` arrays:

```bash
gpu-forecast calibrate --input "${FIT_PIT_JSON:?}" --execute \
  --out results/generated/qac_map.json
```

The fit enforces fixed QAC nodes, shrinkage, monotonicity, endpoint pinning,
mass conservation and Fit isolation.  Assessment/Test labels are never used
for fitting.

## 6. Equal-sample gradient fairness diagnostic

`gpu-forecast` does not run training from this diagnostic.  With frozen
diagnostic snapshots and derived condition arrays available, run:

```bash
python scripts/run_fairness_diagnostics.py --execute \
  --research-root "${GPU_FORECASTING_RESEARCH_ROOT:?}" \
  --out results/generated/fairness_diagnostics
```

It compares 1-sample Gibbs, 32-sample Gibbs independent chains, sequential
chain, raw-joint estimator ablation and stored 32-sample SA Visible-RB on
identical snapshots; it calls no SA solver and performs no training.

## 7. Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Tests requiring optional frozen research assets or PyTorch skip explicitly
when those assets are unavailable.  The delivered frozen-asset tests run when
`results/frozen/` is present.
