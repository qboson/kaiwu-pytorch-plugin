# Data format, partitions and leakage protection

## OriginBundle NPZ

Each GPU may have one or more NPZ input bundles with keys:

| Key | Required | Shape | Meaning |
|---|---|---|---|
| `origins` | yes | `[N]` int64 | Origin hour indices on the target curve |
| `conditions` or `conds` | yes | `[N,18W+11]` float64 | Standardised condition vectors |
| `targets` or `y` | yes | `[N,4]` float64 | Demand at `origin+1..origin+4` |
| `anchors` | yes | `[N]` float64 | Target GPU demand at the origin hour |
| `bits` | no | `[N,28]` int8 | Visible Gray bits; encoded with `--codec` when absent |
| `centre_values` | no | `[N,4]` float64 | Physical centre values; derived when absent |
| `gpu` | no | scalar string | GPU name |

Condition vectors have length `18W+11`: three W-hour series of submitted GCU,
submitted job count and target history (6 channels each), six active-GCU
channels and five calendar features.  Windows and dimensions:

| GPU | W | Condition dim |
|---|---:|---:|
| A10-P01 | 24 | 443 |
| A100-P00 | 12 | 227 |
| A800-P00 | 12 | 227 |
| GPU1-P00 | 12 | 227 |
| GPU2-P01 | 24 | 443 |
| H800-P00 | 12 | 227 |

Standardisation and codec centres are fitted on Train origins only; never fit
them on Validation/Fit/Assessment/Test.

## Anchor semantics

The mathematical anchor is the raw origin-hour target demand
`Y[origin, gpu]`.  All evaluation and calibration partitions (Validation,
Fit, Assessment and Historical Test) use this raw value.  The generic
`build_origin_bundle` follows the same rule.

The frozen replay entry `build_frozen_origin_bundle` differs only for Train:
Train retains the historical float32 last-frame standardised demand inverse
path to preserve frozen codec bits, checkpoints and legacy replay identity.
New evaluation/calibration comparisons must use raw `Y[origin,gpu]` and must
not reuse the Train inverse path for Validation.  The frozen QAC maps and
frozen tables in `results/frozen/` were regenerated with raw evaluation
anchors and the 64-ULP PIT coincidence guard.

## Time partitions

| Partition | Origins | Count | Use |
|---|---|---:|---|
| Train | 47-3086 | 3040 | Training, residual library, standardisation |
| Validation / dev | 3091-3748 | 658 | Exposed development reference |
| Reused primary | 3549-3748 | 200 | Reused primary evaluation range |
| QAC Fit | 3091-3417 | 327 | QAC map fitting only |
| QAC Embargo | 3418-3421 | 4 | Isolation; no fit or ranking |
| QAC Assessment | 3422-3748 | 327 | Out-of-sample calibrated evaluation |
| Historical Test | 3753-4412 | 660 | Exposed and frozen historical Test |

Validation-658 and Historical-Test-660 are historically exposed ranges, not
new unseen holdout evidence.  Fit-inclusive Validation must not be presented as
an out-of-sample QAC ranking set.  Models are selected and fitted only on Train
and QAC maps only on Fit-327.

## Seeds and budgets

- Training seeds: 42 and 43; primary customer tables use seed 42.
- Six GPUs x 7908 model-origins for B/F Validation + Historical Test.
- Gibbs inference: 32 chains x 64 samples = 2048 per condition.
- SA inference: 64 calls x 32 samples = 2048 per condition; no screening/dedup.
- QAC: one map per GPU/backend, 11 fixed nodes, shrinkage 0.50, pooled four
  horizons, 1308 Fit PITs per map (`327 x 4`).
- Bootstrap: 2000 replicates, block 24, seed 20261207, reused frozen results.
- V3.0 historical Copula uses 4096 scenarios (two groups of 2048) and is an
  independent optional module, not part of the 2048-scenario benchmark.

## Leakage and execution boundaries

Do not refit standardisation, codec centres or QAC maps on Validation/Test; do
not substitute Exact for real Gibbs/SA training or inference; do not attach
Copula to the CRBM-SA or QAC default chain; do not start full training or full
prediction without explicit cost/confirmation/SDK/budget gates.
