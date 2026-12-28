# Bilateral QBM-VAE for Compound–Protein Interaction Prediction (`BiVAE-CPI`)

**Language Versions**: [中文](README_ZH.md) | [English](README.md)

This example reproduces the Compound–Protein Interaction (CPI) benchmark from
*BiVAE-CPI: An Interpretable Generative Model Using a Bilateral Variational
Autoencoder for Compound–Protein Interaction Prediction* (Issue #69) and
replaces the independent isotropic Gaussian priors with coupled Boltzmann
Machine priors built on `kaiwu.torch_plugin`.

## Method and KPP Integration

In standard BiVAE-CPI, compound and protein latent variables follow independent
isotropic Gaussian priors $\mathcal{N}(0, I_k)$. Real drug–target binding relies
on combinatorial co-occurrence of pharmacophores and binding-pocket motifs, so
coupled discrete latent priors are a natural fit.

| Component | KPP / Module Usage | Role |
| --- | --- | --- |
| `BilateralQBMVAE.compound_bm`, `protein_bm` | `kaiwu.torch_plugin.BoltzmannMachine` (or `RestrictedBoltzmannMachine`) | Coupled latent priors over $k$ binary motifs, updated via `bm.objective(sigmoid(q.detach()), bm.sample(sampler))` |
| `MixtureGeneric` posterior | `kaiwu.torch_plugin.qvae_dist_util.MixtureGeneric` | DVAE# continuous-binary implicit reparameterization and posterior entropy |
| `BilateralGaussianVAE` | Matched PyTorch baseline | Same encoder/decoder capacity and interaction scale, with independent Gaussian KL |
| `BilateralQBMVAE(coupled=False)` (`BiBernVAE`) | Zero-coupling ablation | Fixes `quadratic_coef == 0` to isolate the gain from pairwise Boltzmann couplings |
| `BilateralCPIClassifier` | Pure-PyTorch `PurePyTorchGIN` + `GatedProteinCNN` + Morgan FP | End-to-end multimodal CPI fusion without requiring DGL |

## Sampler Backends (Local SA, Kaiwu SA, and CIM)

`samplers.py` exposes a unified `create_sampler(backend=...)` helper:

- `local_sa` (default): Offline NumPy Metropolis-Hastings / simulated annealing
  sampler following the Kaiwu Ising Hamiltonian $H(s) = -s^\top J s$. Runs
  without a Kaiwu license for CI and offline benchmarking.
- `sa`: Kaiwu SDK `SimulatedAnnealingOptimizer` (requires local SDK license).
- `cim`: Kaiwu SDK `CIMOptimizer` wrapped with `PrecisionReducer` (requires
  local SDK license and CIM quota).

To run `BilateralQBMVAE` with a Kaiwu CIM sampler directly:

```python
import kaiwu as kw
from example.bivae_cpi.models import BilateralModelConfig, BilateralQBMVAE
from example.bivae_cpi.samplers import create_sampler

kw.common.CheckpointManager.save_dir = "checkpoints"
sampler = create_sampler("cim", num_reads=32, save_dir="checkpoints", precision=8)
model = BilateralQBMVAE(BilateralModelConfig(latent_dim=24))
neg_compound, neg_protein = model.sample_priors(sampler)
```

## Setup and Quick Start

Install KPP from the repository root and the lightweight example dependencies
(no DGL or RDKit required for precomputed or synthetic runs):

```bash
python -m pip install -e .
python -m pip install -r example/bivae_cpi/requirements.txt
```

### 1. Offline Smoke Run (No Dataset Download or License Required)

```bash
python example/bivae_cpi/train_benchmark.py \
  --dataset synthetic --model all --mode end_to_end \
  --sampler local_sa --seeds 42 --epochs 5 --e2e-epochs 3 \
  --output-dir example/bivae_cpi/runs/smoke
```

### 2. Reproduce on the Official `BiVAE-CPI` Datasets (`Human` and `C. elegans`)

Clone the upstream paper dataset repository [YuBinLab-QUST/BiVAE-CPI](https://github.com/YuBinLab-QUST/BiVAE-CPI)
to a local directory (external data is not committed to KPP), then run:

```bash
git clone --depth 1 https://github.com/YuBinLab-QUST/BiVAE-CPI.git /path/to/BiVAE-CPI

python example/bivae_cpi/train_benchmark.py \
  --dataset human --data-dir /path/to/BiVAE-CPI \
  --split random_pair --model all --mode bilateral \
  --sampler local_sa --seeds 42 43 44 --epochs 25 --batch-size 256 \
  --output-dir example/bivae_cpi/reference_results

python example/bivae_cpi/train_benchmark.py \
  --dataset celegans --data-dir /path/to/BiVAE-CPI \
  --split random_pair --model all --mode bilateral \
  --sampler local_sa --seeds 42 43 44 --epochs 25 --batch-size 256 \
  --output-dir example/bivae_cpi/reference_results
```

Switch `--sampler sa` or `--sampler cim` after activating your Kaiwu SDK license
(`python example/license_activate.py`), or pass `--mode end_to_end` to train the
full multimodal GIN + Gated-CNN + Morgan-fingerprint fusion classifier.

Regenerate the comparison figure from the saved JSON summaries:

```bash
python example/bivae_cpi/plot_results.py \
  --summaries example/bivae_cpi/reference_results/summary_human_random_pair.json \
              example/bivae_cpi/reference_results/summary_celegans_random_pair.json \
  --output example/bivae_cpi/reference_results/comparison.png
```

Run the offline unit and integration test suite:

```bash
KPP_STATS_ENABLED=false pytest tests/test_bivae_cpi.py -v
```

## Reference Results (Leak-Free 3-Seed Benchmark)

> **Evaluation protocol note**: The original BiVAE-CPI training script constructs
> the full interaction matrix before splitting train/validation/test pairs. Our
> benchmark enforces strict disjoint 70/10/20 train/validation/test splits
> (`seeds = 42, 43, 44`), selects checkpoints and F1 thresholds strictly on the
> validation split, and matches hidden width (`128`), latent dimension (`24`),
> dropout (`0.15`), interaction scale initialization (`2.0`), and training budget
> (`25` epochs, `batch_size = 256`, `lr = 1e-3`) across all three models.

### `Human` (`6,212` pairs: `3,364` positive / `2,848` negative)

| Model | Prior | ROC-AUC | AUPRC | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `BiVAE` (Baseline) | Isotropic Gaussian $\mathcal{N}(0, I)$ | `0.9659 ± 0.0029` | `0.9640 ± 0.0066` | `0.9229 ± 0.0021` | `0.8989 ± 0.0119` | `0.9485 ± 0.0127` |
| `BiBernVAE` (Ablation) | Uncoupled Bernoulli ($J = 0$) | `0.9338 ± 0.0057` | `0.9496 ± 0.0048` | `0.8646 ± 0.0065` | `0.8427 ± 0.0216` | `0.8891 ± 0.0291` |
| **`BiQBMVAE` (KPP BM)** | **Coupled `BoltzmannMachine`** | **`0.9665 ± 0.0024`** | **`0.9692 ± 0.0056`** | `0.9188 ± 0.0080` | **`0.9041 ± 0.0043`** | `0.9341 ± 0.0124` |

### `C. elegans` (`7,511` pairs: `3,893` positive / `3,618` negative)

| Model | Prior | ROC-AUC | AUPRC | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `BiVAE` (Baseline) | Isotropic Gaussian $\mathcal{N}(0, I)$ | `0.9834 ± 0.0013` | `0.9797 ± 0.0053` | `0.9502 ± 0.0052` | `0.9666 ± 0.0113` | `0.9345 ± 0.0103` |
| `BiBernVAE` (Ablation) | Uncoupled Bernoulli ($J = 0$) | `0.9687 ± 0.0009` | `0.9732 ± 0.0014` | `0.9065 ± 0.0025` | `0.9151 ± 0.0062` | `0.8982 ± 0.0085` |
| **`BiQBMVAE` (KPP BM)** | **Coupled `BoltzmannMachine`** | **`0.9850 ± 0.0033`** | **`0.9856 ± 0.0049`** | `0.9480 ± 0.0070` | `0.9572 ± 0.0159` | **`0.9392 ± 0.0061`** |

![BiVAE vs BiBernVAE vs BiQBMVAE comparison](reference_results/comparison.png)

### Key Findings and Scope Notes

1. **Higher ranking quality on both datasets**: `BiQBMVAE` improves mean AUPRC
   by **+0.52%** on `Human` (`0.9692` vs `0.9640`) and **+0.59%** on `C. elegans`
   (`0.9856` vs `0.9797`), and improves mean ROC-AUC on both datasets (`0.9665`
   vs `0.9659` on `Human`, `0.9850` vs `0.9834` on `C. elegans`).
2. **Boltzmann couplings drive the gain**: Disabling `quadratic_coef` in
   `BiBernVAE` degrades ROC-AUC by **-3.27%** on `Human` and **-1.63%** on
   `C. elegans` (and F1 by **-5.42%** / **-4.15%**). Learned BM coupling norms
   reach `3.1–7.3` (recorded in `reference_results/summary_*.json`).
3. **Scope**: The reference summaries above use the offline `local_sa`
   Metropolis-Hastings sampler on CPU (`Python 3.12.10`, `PyTorch 2.7.0+cpu`,
   `NumPy 2.2.6`). Cloud CIM hardware speedup is not claimed here; users with
   Kaiwu SDK credentials can run `--sampler sa` or `--sampler cim` directly.

## References and Third-Party Licenses

- Original paper & dataset: [YuBinLab-QUST/BiVAE-CPI](https://github.com/YuBinLab-QUST/BiVAE-CPI)
  (re-implemented cleanly in pure PyTorch without copying external code).
- Dependencies used: PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause),
  scikit-learn (BSD-3-Clause), Matplotlib (PSF-based), Kaiwu SDK / KPP
  (Apache-2.0).
