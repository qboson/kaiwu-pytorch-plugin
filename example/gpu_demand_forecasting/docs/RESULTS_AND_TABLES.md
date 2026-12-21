# Frozen results, tables and verification assets

All frozen evidence is read-only; re-aggregation writes to `results/generated/`.

| File / directory | Content |
|---|---|
| `results/frozen/EXP-05/tables/TABLE-01..10*.csv` | Final baseline, QAC, paired comparison, joint/tail, fidelity, composite, runtime and Exact diagnostic tables |
| `results/frozen/EXP-05/A3_PER_ORIGIN_METRICS.npz` | Authoritative per-origin score arrays; corrected validation anchors and QAC metrics |
| `results/frozen/EXP-05/A3_BOOTSTRAP.json` | 2000-replicate block bootstrap entries and paired deltas |
| `results/frozen/EXP-05/A3_COMPOSITE_INDEX.csv` | Per-GPU and six-GPU composite index rows |
| `results/frozen/EXP-05/A3_PER_GPU_TRACK_METRICS.csv`, `A3_PER_HORIZON_METRICS.csv` | Per-GPU and per-horizon metric records |
| `results/frozen/EXP-05/A3_FINAL_TABLES.json` | Index and SHA256 of final tables |
| `results/frozen/EXP-05/ASSET_CLOSURE.json` | Old-to-new SHA256 provenance for all changed/added frozen assets |
| `results/frozen/EXP-06/` | Corrected QAC maps, sidecar, Fit PIT, calibrated Assessment/Test PMFs, summary and mass checks; Residual LSTM-QAC reference maps/diagnostics |
| `results/frozen/EXP-03/` | Frozen training/gradient records; `fairness/` contains equal-sample Gibbs/SA diagnostic evidence |
| `results/frozen/EXP-07/` | Joint per-origin scores, risk screen and historical Copula evidence |
| `results/frozen/EXP-08/` | Composite detail, runtime/sample budget and timing |
| `results/manifest.json` | SHA256 and size registry for delivered frozen files |

`gpu-forecast evaluate --execute` and `gpu-forecast reproduce --level aggregate`
recompute TABLE-01/02/03/04/08/10 and TABLE-05 direct J from the frozen per-origin
NPZ and must report `all_pass=true`.  Tables 05/06/07/09 include historical
block-bootstrap, joint/scenario or runtime evidence that is verified by
manifest identity and dedicated audit scripts rather than re-generated during
aggregate evaluation.

Validation/Fit/Assessment/Test anchors use raw `Y[origin,gpu]`; QAC maps are
fitted only on Fit-3091..3417.  P99-only sensitivity index, the four-dimensional
composite index and bootstrap replicate aggregation follow the definitions in
`docs/ARCHITECTURE.md`.
