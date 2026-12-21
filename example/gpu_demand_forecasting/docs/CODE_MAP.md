# Source code map

| Module / script | Responsibility |
|---|---|
| `src/gpu_forecasting/crbm.py` | Conditional CRBM energy, free energy, exact marginal/joint, serialisation |
| `src/gpu_forecasting/encoding.py` | DDA-H centre construction, reflected Gray encoding/decoding |
| `src/gpu_forecasting/data.py` | Condition features, frozen data entry, partitions, anchor rules |
| `src/gpu_forecasting/samplers/gibbs.py` | Gibbs sampling and frozen float32 replay |
| `src/gpu_forecasting/samplers/exact.py` | Exact hidden enumeration and Exact-IID joint draws |
| `src/gpu_forecasting/samplers/ising.py` | CRBM-to-Ising mapping, spin decoding and energy identity |
| `src/gpu_forecasting/samplers/kaiwu_sa.py` | Optional Kaiwu SA adapter, budgets, seed namespace and license checks |
| `src/gpu_forecasting/training.py` | CD-k/Exact/Visible-RB training statistics and SGD step |
| `src/gpu_forecasting/frozen_training.py` | Bounded frozen single-step/short replay with identity comparisons |
| `src/gpu_forecasting/training_protocol.py` | Frozen 950-update constants, asset assembly verification, protocol lock and step schedule |
| `src/gpu_forecasting/full_training.py` | Full 950-update training runner, checkpoints, diagnostics and recovery |
| `src/gpu_forecasting/forecasting.py` | Prediction decoders, PMF construction and backend dispatch |
| `src/gpu_forecasting/calibration.py` | QAC fitting, monotone map, randomized PIT with 64-ULP guard |
| `src/gpu_forecasting/copula.py` | Optional historical empirical-Copula helpers |
| `src/gpu_forecasting/baselines.py` | Persistence, ETS and Residual LSTM probability models |
| `src/gpu_forecasting/metrics.py` | CRPS, pinball, interval, joint ES/VS, composite index and block indices |
| `src/gpu_forecasting/evaluation.py` | Frozen table recomputation, six-GPU aggregation, bootstrap, manifest checks |
| `src/gpu_forecasting/gradient_diagnostics.py` | Equal-sample Gibbs/SA negative-phase gradient diagnostics |
| `src/gpu_forecasting/sa_budget.py`, `sa_ledger.py` | SA budget contract and persistent call-ledger state machine |
| `src/gpu_forecasting/ledger_io.py` | Atomic-file, locking and process-identity helpers for the SA ledger |
| `src/gpu_forecasting/ledger_audit.py` | Pure structural audit of ledger JSONL rows |
| `src/gpu_forecasting/rescore.py` | Manifest/coverage/QAC/grid/joint rescoring for imported prediction assets |
| `src/gpu_forecasting/cli.py` | `gpu-forecast` commands, output guard, safety gates and reproduction levels |
| `scripts/run_fairness_diagnostics.py` | Offline equal-sample gradient diagnostic runner |
| `scripts/build_prediction_manifest.py` | Manifest builder for imported existing prediction assets |
| `scripts/train.py`, `predict.py`, `calibrate.py`, `evaluate.py`, `reproduce.py` | Thin CLI wrappers |
