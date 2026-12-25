**Language Versions**: [中文](README_ZH.md) | [English](README.md)

# Equilibrium Propagation on UCI Wine

This example trains a compact layered `EquilibriumPropagation` network (`13-8-3` spins) on scikit-learn's bundled **UCI Wine** cultivar classification dataset (`sklearn.datasets.load_wine()`). It runs completely offline on CPU within seconds, requires zero dataset downloads, and compares EP against a classical `LogisticRegression` baseline on the identical leakage-free split.

## Overview

- **Zero core changes**: nothing under `src/kaiwu/torch_plugin/` is modified; the script uses only the public `EquilibriumPropagation` API.
- **Leakage-free preprocessing**: raw samples are first stratified into `train` / `val` / `test`, and `StandardScaler` is fitted **only** on `train` before transforming `val` and `test`.
- **Two Ising solver modes**:
  - `--sampler exact` (default): exact vectorized $2^n$ spin enumerator (`8 + 3 = 11` spins = 2,048 states), requiring no Kaiwu SDK license and completing in ~4 seconds on CPU.
  - `--sampler sa`: Kaiwu's `SimulatedAnnealingOptimizer` (requires a locally activated Kaiwu SDK license via `python example/license_activate.py`).
- **Best-epoch checkpointing & evaluation**: selects the best checkpoint by validation accuracy / macro-F1, optionally saves `checkpoint.pt` + `summary.json`, and supports standalone `--evaluate` restoration.

## Layout

```text
example/ep_wine/
├── train_wine.py      # data loading, EP training, exact/SA solver, LogReg baseline, CLI
├── requirements.txt   # extra dependency (scikit-learn)
├── README.md          # English documentation
└── README_ZH.md       # Chinese documentation
```

## Dataset and Leakage-Free Split

`sklearn.datasets.load_wine()` contains **178** wine samples with **13** continuous chemical features across **3** cultivars (`class_0`: 59, `class_1`: 71, `class_2`: 48).

With default `--test-size 0.2 --val-size 0.2 --split-seed 42`:

| Split | Samples | Purpose |
| --- | ---: | --- |
| `train` | 113 | Fit `StandardScaler`, train EP & `LogisticRegression` |
| `val` | 29 | Track per-epoch validation accuracy / macro-F1 & select best epoch |
| `test` | 36 | Final held-out evaluation only |

## Setup and Execution

Install the plugin and the example dependency from the repository root:

```sh
python -m pip install -e .
python -m pip install -r example/ep_wine/requirements.txt
```

Run the default offline exact-solver training and evaluation (~4 seconds on CPU):

```sh
python example/ep_wine/train_wine.py
```

Save `checkpoint.pt` and `summary.json` to a new output directory, then evaluate the saved checkpoint:

```sh
python example/ep_wine/train_wine.py --output-dir runs/ep-wine
python example/ep_wine/train_wine.py --evaluate runs/ep-wine/checkpoint.pt --output-dir runs/ep-wine-eval
```

Use `--validation-only` during hyperparameter tuning to avoid touching the test split:

```sh
python example/ep_wine/train_wine.py --validation-only --hidden 8 --epochs 20
```

To run with Kaiwu Simulated Annealing instead of the exact enumerator (activate your local SDK license first with `python example/license_activate.py`):

```sh
python example/ep_wine/train_wine.py --sampler sa --sa-iterations 50
```

## Reference Results (CPU, Default Config)

Default configuration: `hidden=8`, `epochs=20`, `batch_size=16`, `lr=0.05`, `beta=1.5`, `weight_decay=1e-3`, `seed=42`, `split_seed=42`, `--sampler exact`.

| Model | Val Accuracy | Test Accuracy | Test Macro-F1 | Runtime |
| --- | ---: | ---: | ---: | ---: |
| Equilibrium Propagation (`13-8-3`, exact) | 96.55% | 94.44% | 0.9453 | 3.85 s |
| `LogisticRegression` baseline | 100.00% | 97.22% | — | < 0.1 s |

> **Note**: EP's correlation-difference objective `(E_nudged - E_free) / beta` can take negative values and must not be compared numerically with cross-entropy loss.
