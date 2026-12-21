# Data format and asset assembly

This software does not embed raw business data, model weights, large
prediction/scenario archives or Kaiwu SDK credentials/licenses.  Required
external assets are registered by relative path and SHA256 in
`assets/registry.json`; missing assets are reported explicitly rather than
fabricated.

## 1. OriginBundle NPZ

For each GPU one or more NPZ bundles may be supplied:

| Key | Required | Shape | Meaning |
|---|---|---|---|
| `origins` | yes | `[N]` int64 | Origin hour indices on the target curve |
| `conditions` or `conds` | yes | `[N,18W+11]` float64 | Standardised condition vectors |
| `targets` or `y` | yes | `[N,4]` float64 | Demand at `origin+1..origin+4` |
| `anchors` | yes | `[N]` float64 | Origin-hour target demand `Y[origin,gpu]` |
| `bits` | no | `[N,28]` int8 | Visible reflected-Gray bits; encoded with `--codec` if absent |
| `centre_values` | no | `[N,4]` float64 | Physical residual centres; computed if absent |
| `gpu` | no | scalar string | GPU name |

Physical demand is `value = max(0, anchor + centre)`.  Four horizons x seven
bits give 28 visible units and 128 physical states per horizon.  DDA-H centre
tables are not restricted to `-64..63`: state indices are `0..127` with zero
state 64 and a fixed central residual range `-16..16`; tail states depend on the
frozen GPU codec.

## 2. Condition vectors

Condition-R1 has length `18W+11`: submitted GCU, submitted job count and target
history each have 6 channels x W hours, plus 6 active-GCU channels and 5
calendar features (hour sin/cos, weekday sin/cos, workday flag).

| GPU | W | Condition dim |
|---|---:|---:|
| A10-P01 | 24 | 443 |
| A100-P00 | 12 | 227 |
| A800-P00 | 12 | 227 |
| GPU1-P00 | 12 | 227 |
| GPU2-P01 | 24 | 443 |
| H800-P00 | 12 | 227 |

Fit standardisation parameters on Train origins only; never use Validation or
Test statistics.

## 3. Anchor semantics

The anchor is raw origin-hour target demand `Y[origin,gpu]`.  Validation, Fit,
Assessment and Historical Test all use this raw value.  The generic
`build_origin_bundle` uses raw anchors.

`build_frozen_origin_bundle` is the frozen research replay entry.  Train keeps
the historical float32 last-frame standardised demand inverse path to preserve
frozen codec bits, checkpoints and legacy replay identity.  Validation/dev,
Assessment/Fit and Historical Test use raw `Y[origin,gpu]`; standardisation is
fitted on the complete Train origins and reused.  Conditions are float32.
Frozen counts are Train 3040, Validation 658 and Test 660 origins per GPU
(26148 condition vectors total across six GPUs).

Using the generic raw anchor on full Train would change the frozen DDA-H codes;
the frozen entry checks packaged codec bits and fails on mismatch.  Executable
example: `python examples/frozen_data_entry.py`; explicit view:
`configs/frozen_data_entry.yaml`.

## 4. DDA-H codec assets

`assets/codecs/<GPU>/DDA_H_V1.npz` is authoritative and stores `centres`
(`[4,128]` integers/floats as frozen), edges, zero-state indices, support and
metadata.  The adjacent `.json` is a convenience view only.

- Reflected Gray map `g = k ^ (k >> 1)`; physical index 64 is zero residual.
- Visible bits use little-endian 7-bit expansion per horizon.
- GPU1 `train_bits` in the packaged NPZ are BINARY physical codes, not Gray
  training bits.  Training reads `train_codes` and remaps through
  `codes_to_gray_bits`; `data.frozen_train_bits_semantics("GPU1-P00")` returns
  `{"key": "train_bits", "semantics": "BINARY"}`; the other five GPUs are GRAY.

## 5. Time partitions

See `docs/DATA_AND_PARTITIONS.md` for origin ranges, QAC Fit/Embargo/Assessment/
Test isolation and leakage rules.

## 6. Budgets and seeds

- Training seeds 42 and 43; primary customer tables use seed 42.
- Gibbs inference: 32 chains x 64 samples = 2048 samples/condition.
- SA inference: 64 calls x 32 samples = 2048 samples/condition; retention
  keeps duplicates without screening.
- QAC: one map per GPU/backend, 11 fixed nodes, shrinkage 0.50, four horizons
  pooled, 1308 Fit PITs per map (`327 x 4`).
- Bootstrap: 2000 replicates, block length 24, seed 20261207.
- V3.0 Copula: 4096 scenarios (two groups x 2048); independent historical
  optional module, never mixed with the 2048-scenario benchmark ranking.

## 7. Asset rights and boundaries

See `assets/registry.json` for delivered codecs/QAC map and internal-only asset
registration.  Internal-only weights, residual libraries, raw predictions and
scenario archives are not delivered; verify data, weight, SDK and third-party
rights before reproduction.  Never refit standardisation, codec centres or QAC
maps on Validation/Test; never substitute Exact for real Gibbs/SA training or
inference; never start unapproved full training/prediction or real SDK calls.
