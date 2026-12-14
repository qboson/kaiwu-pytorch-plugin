**Language Versions**: [中文](README_ZH.md) | [English](README.md)

# QVAE Representation Learning on UCI Iris

This example subclasses `QVAE` with a compact MLP encoder/decoder and a `RestrictedBoltzmannMachine` latent prior to perform unsupervised representation learning and reconstruction on scikit-learn's bundled **UCI Iris** dataset (`sklearn.datasets.load_iris()`). It runs completely offline on CPU within ~1 second, requires zero dataset downloads, and evaluates both reconstruction MSE, RBM prior sampling, and downstream linear-probe / KMeans clustering quality.

## Overview

- **Zero core changes**: nothing under `src/kaiwu/torch_plugin/` is modified; the script uses only public `QVAE` and `RestrictedBoltzmannMachine` APIs.
- **Leakage-free preprocessing**: raw samples are first stratified into `train` / `val` / `test`, and `StandardScaler` is fitted **only** on `train` before transforming `val` and `test`.
- **Two Boltzmann sampler modes**:
  - `--sampler exact` (default): exact vectorized $2^n$ Boltzmann Ising sampler (`ExactBoltzmannSampler`, default 10 latent spins = 1,024 states, drawing 64 samples from $\exp(-E/T)$), requiring no Kaiwu SDK license.
  - `--sampler sa`: Kaiwu's `SimulatedAnnealingOptimizer` (requires a locally activated Kaiwu SDK license via `python example/license_activate.py`).
- **Downstream & baseline checks**: compares QVAE test MSE against a classical 2D `PCA` baseline and compares unsupervised latent linear-probe accuracy against raw-feature `LogisticRegression`, plus `KMeans` Adjusted Rand Index (ARI) and RBM prior sample statistics.

## Layout

```text
example/qvae_iris/
├── train_iris.py      # data loading, IrisQVAE model, exact/SA sampler, baselines, CLI
├── requirements.txt   # extra dependency (scikit-learn)
├── README.md          # English documentation
└── README_ZH.md       # Chinese documentation
```

## Dataset and Leakage-Free Split

`sklearn.datasets.load_iris()` contains **150** flower samples with **4** continuous morphological features across **3** species (`setosa`, `versicolor`, `virginica`; 50 samples each).

With default `--test-size 0.2 --val-size 0.25 --split-seed 42`:

| Split | Samples | Purpose |
| --- | ---: | --- |
| `train` | 90 | Fit `StandardScaler`, train `IrisQVAE`, fit linear probe & `PCA(2)` |
| `val` | 30 | Track validation MSE, select best checkpoint, validate linear probe |
| `test` | 30 | Final held-out reconstruction, probe, and clustering evaluation only |

## Setup and Execution

Install the plugin and the example dependency from the repository root:

```sh
python -m pip install -e .
python -m pip install -r example/qvae_iris/requirements.txt
```

Run the default offline exact-sampler training and evaluation (~1.2 seconds on CPU):

```sh
python example/qvae_iris/train_iris.py
```

Save `checkpoint.pt` and `summary.json` to a new output directory, then evaluate the saved checkpoint:

```sh
python example/qvae_iris/train_iris.py --output-dir runs/qvae-iris
python example/qvae_iris/train_iris.py --evaluate runs/qvae-iris/checkpoint.pt --output-dir runs/qvae-iris-eval
```

Use `--validation-only` during hyperparameter tuning to skip loading/evaluating the test split:

```sh
python example/qvae_iris/train_iris.py --validation-only --latent 10 --epochs 150
```

To run with Kaiwu Simulated Annealing instead of the exact Boltzmann sampler (activate your local SDK license first with `python example/license_activate.py`):

```sh
python example/qvae_iris/train_iris.py --sampler sa --sa-iterations 50
```

## Reference Results (CPU, Default Config)

Default configuration: `hidden=32`, `latent=10`, `epochs=150`, `lr=0.02`, `dist_beta=5.0`, `kl_beta=0.01`, `weight_decay=1e-4`, `seed=42`, `split_seed=42`, `--sampler exact`.

| Metric | Value | Notes |
| --- | ---: | --- |
| Validation MSE | 1.0937 → 0.2242 | Best epoch 142 |
| Test MSE | 0.9083 → 0.1634 | Classical `PCA(2)` test MSE: `0.0356` |
| Latent linear probe (Val / Test) | 93.33% / 96.67% | Raw-feature `LogisticRegression` test: `93.33%` |
| Latent KMeans ARI (Test) | 0.5350 | Unsupervised 3-cluster evaluation |
| Mean RBM energy (Test) | -5.6509 | Runtime: `1.68 s`, `solve_calls=151` |
