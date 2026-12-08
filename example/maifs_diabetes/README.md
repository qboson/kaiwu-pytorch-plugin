**Language Versions**: [中文](README_ZH.md) | [English](README.md)

# MAIFS Feature Selection on Clinical Diabetes Progression

This example applies `kaiwu.torch_plugin.FeatureSelectionWrapper` (MAIFS) to scikit-learn's bundled real clinical **Diabetes** regression benchmark (`sklearn.datasets.load_diabetes()`). It runs completely offline on CPU in a few seconds with zero dataset downloads and no Kaiwu SDK license required, comparing a full-feature linear regression baseline against cardinality-constrained QUBO feature selection on an identical leakage-free split.

## Overview

- **Zero core changes**: nothing under `src/kaiwu/torch_plugin/` is modified; the script uses only the public `FeatureSelectionWrapper` API.
- **Leakage-free preprocessing**: raw patient records are first split into `train` / `val` / `test`, and both `StandardScaler` (features) and target normalization statistics (`mean` / `std`) are fitted **only** on `train`. Predictions are mapped back to the original clinical progression scale before reporting MSE and $R^2$.
- **QUBO-driven hard-mask selection**: during training, `FeatureSelectionWrapper` computes the exact gradient and Hessian with respect to the feature mask, formulates the cardinality-constrained QUBO, and solves it with the built-in offline `local_search` backend (`--solver local_search`, default) or optional Kaiwu Simulated Annealing (`--solver sa`, requires local license activation via `python example/license_activate.py`).
- **Clinical interpretability**: with `--cardinality-k 3`, MAIFS selects `['bmi', 'bp', 's5']` (body mass index, average blood pressure, and log serum triglycerides), cutting 70% of features while improving held-out test MSE and $R^2$ over the 10-feature baseline.

## Layout

```text
example/maifs_diabetes/
├── train_diabetes.py  # leakage-free loader, full baseline, MAIFS wrapper, CLI
├── requirements.txt   # extra dependency (scikit-learn)
├── README.md          # English documentation
└── README_ZH.md       # Chinese documentation
```

## Dataset and Leakage-Free Split

`sklearn.datasets.load_diabetes()` contains **442** diabetes patients with **10** baseline physiological features (`age`, `sex`, `bmi`, `bp`, `s1`, `s2`, `s3`, `s4`, `s5`, `s6`) and a quantitative target measuring disease progression one year after baseline.

With default `--test-size 0.2 --val-size 0.2 --split-seed 42`:

| Split | Samples | Purpose |
| --- | ---: | --- |
| `train` | 282 | Fit `StandardScaler` & target stats, train full baseline and MAIFS model |
| `val` | 71 | Validation MSE and $R^2$ monitoring |
| `test` | 89 | Held-out final evaluation only |

## Setup and Execution

Install the plugin and the example dependency from the repository root:

```sh
python -m pip install -e .
python -m pip install -r example/maifs_diabetes/requirements.txt
```

Run the default offline pure-CPU example (`--cardinality-k 3`, `--solver local_search`):

```sh
python example/maifs_diabetes/train_diabetes.py
```

Select top-4 clinical features and save the full JSON summary report:

```sh
python example/maifs_diabetes/train_diabetes.py --cardinality-k 4 --output-json runs/maifs_diabetes_k4.json
```

Run with Kaiwu Simulated Annealing instead of `local_search` (activate your local SDK license first with `python example/license_activate.py`):

```sh
python example/maifs_diabetes/train_diabetes.py --solver sa --cardinality-k 3
```

## CLI Arguments

| Argument | Default | Description |
| --- | ---: | --- |
| `--cardinality-k` | `3` | Target number of clinical features to select (`1 <= k <= 10`) |
| `--epochs` | `100` | Weight-training epochs with periodic QUBO mask updates |
| `--mask-update-epochs` | `25` | Epoch interval between `FeatureSelectionWrapper` mask updates |
| `--finetune-epochs` | `20` | Post-selection epochs with the final binary mask fixed |
| `--batch-size` | `32` | Mini-batch size for Adam optimization |
| `--lr` | `0.05` | Adam learning rate |
| `--lambda-reg` | `0.0` | Linear QUBO sparsity penalty per selected feature |
| `--solver` | `local_search` | QUBO backend (`local_search` offline, or `sa` with Kaiwu license) |
| `--solver-max-iter` | `1000` | Iteration budget passed to the QUBO solver |
| `--test-size` | `0.2` | Held-out test fraction in `(0, 0.5)` |
| `--val-size` | `0.2` | Validation fraction of the train+val pool in `(0, 0.5)` |
| `--split-seed` | `42` | Random seed for deterministic train/val/test splitting |
| `--seed` | `42` | Random seed for PyTorch parameter initialization |
| `--output-json` | `None` | Optional path to atomically save a JSON summary report |

## Reference Results (CPU, Default Config)

Default configuration: `epochs=100`, `mask_update_epochs=25`, `finetune_epochs=20`, `batch_size=32`, `lr=0.05`, `solver=local_search`, `split_seed=42`, `seed=42`. Metrics are reported in original clinical Diabetes target units.

| Model | Features | Selected Clinical Features | Val MSE | Val $R^2$ | Test MSE | Test $R^2$ |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Full-Feature Baseline | 10 / 10 | all 10 features | 2839.89 | 0.4718 | 2915.14 | 0.4498 |
| MAIFS (`--cardinality-k 3`) | 3 / 10 | `bmi`, `bp`, `s5` | 2941.96 | 0.4528 | 2866.69 | 0.4589 |
| MAIFS (`--cardinality-k 4`) | 4 / 10 | `sex`, `bmi`, `bp`, `s5` | 2985.38 | 0.4447 | 2796.37 | 0.4722 |
