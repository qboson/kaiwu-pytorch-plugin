# Bearing Vibration Fault Detection with GBRBM Free Energy

**Language Versions**: [中文](README_ZH.md) | [English](README.md)

This example demonstrates **unsupervised rotating-machinery fault detection** using
`GaussianBernoulliRestrictedBoltzmannMachine` (GBRBM) from `kaiwu-pytorch-plugin`.
Instead of requiring labeled fault waveforms, the model learns the continuous energy
landscape of **healthy** Welch log-power vibration spectra across two operating load
regimes and detects outer-race bearing faults via the analytical **marginal free energy**
$F(v)$.

## Physical Problem & Energy Formulation

Rolling-element bearing outer-race defects generate quasi-periodic, exponentially
decaying high-frequency impulses at the Ball-Pass Frequency Outer Race (BPFO), exciting
a structural resonance around 2.8–3.6 kHz (McFadden & Smith, 1984). Under healthy
operation, spectra reflect shaft harmonics ($1\times$–$4\times$), load-dependent ambient
structural modes, and broadband noise across bimodal low-load and high-load regimes.

A GBRBM couples continuous Gaussian visible units $v \in \mathbb{R}^{D}$ (64 binned
Welch log-power spectral bands from 40 Hz to 5.8 kHz) to binary Bernoulli hidden units
$h \in \{0, 1\}^{H}$ via the Hamiltonian:

$$
E(v, h) = \frac{1}{2} \sum_{i=1}^{D} \frac{(v_i - \mu_i)^2}{\sigma_i^2}
- \sum_{i=1}^{D} \sum_{j=1}^{H} \frac{v_i}{\sigma_i^2} W_{ij} h_j
- \sum_{j=1}^{H} b_j h_j
$$

Marginalizing out the binary hidden partition in closed form yields the exact
free-energy anomaly score (`model.marginal_energy(v)`):

$$
F(v) = \frac{1}{2} \sum_{i=1}^{D} \frac{(v_i - \mu_i)^2}{\sigma_i^2}
- \sum_{j=1}^{H} \operatorname{softplus}\!\left(\sum_{i=1}^{D} \frac{v_i}{\sigma_i^2} W_{ij} + b_j\right)
$$

Lower $F(v)$ indicates higher probability under the learned healthy operating manifold;
out-of-distribution fault spectra exhibit elevated free energy.

## Leakage-Free Pipeline

1. **Disjoint synthesis/split first**: `generate_data.py` constructs independent
   `train` (800 healthy only), `val` (160 healthy + 80 incipient + 80 developed faults),
   and `test` (250 healthy + 125 incipient + 125 developed faults) sets.
2. **Healthy-only scaling**: `StandardScaler` is fitted strictly on `train` and applied
   unchanged to `val` and `test`.
3. **Offline CD-$k$ training**: `train_vibration_gbrbm.py` optimizes
   `GaussianBernoulliRestrictedBoltzmannMachine` using `positive_phase_energy_expectation`,
   `gibbs_sample`, and `energy` with Adam + cosine annealing and `log_var` clamping. No
   fault labels enter parameter optimization, and no Kaiwu hardware/cloud license is
   required for the default workflow.
4. **Fair threshold selection**: The F1 decision threshold is selected strictly on `val`
   and frozen before evaluating the held-out `test` set.
5. **Optional Kaiwu SA Ising hook**: Passing `--use-kaiwu-sa` verifies converting the
   learned Bernoulli hidden layer to a symmetric Ising matrix via
   `model.get_ising_matrix()` and calls `model.sample(SimulatedAnnealingOptimizer(...))`
   when a local Kaiwu SDK license is active in an interactive session.

## Files

| File | Description |
| --- | --- |
| `requirements.txt` | Extra dependencies (`numpy`, `scipy`, `scikit-learn`, `matplotlib`) |
| `generate_data.py` | Deterministic synthetic bearing vibration & Welch log-PSD generator |
| `train_vibration_gbrbm.py` | CLI training, PCA baseline comparison, `metrics.json`, and 300 DPI plot |
| `gbrbm_vibration_fault.ipynb` | Self-contained, Colab-ready interactive tutorial notebook |

## Setup and Usage

Install `kaiwu-pytorch-plugin` from the repository root and the example dependencies:

```sh
python -m pip install -e .
python -m pip install -r example/gbrbm_vibration_fault/requirements.txt
```

Run a fast smoke test (~2 s on CPU):

```sh
python example/gbrbm_vibration_fault/train_vibration_gbrbm.py --quick --output-dir tmp_vibration
```

Run the full experiment (automatically selects CUDA GPU when available):

```sh
python example/gbrbm_vibration_fault/train_vibration_gbrbm.py --epochs 80 --hidden 48 --cd-k 3 --lr 0.005 --output-dir output_vibration
```

Minimal API usage:

```python
import torch
from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GaussianBernoulliRestrictedBoltzmannMachine(
    num_visible=64,
    num_hidden=48,
    is_visible_gaussian=True,
    device=device,
)
sample_spectra = torch.randn(16, 64, device=device)
free_energy_scores = model.marginal_energy(sample_spectra)
ising_matrix = model.get_ising_matrix()
```

## Reference Results (CPU, `seed=42`, Default Config)

Evaluated on the strictly held-out test set (250 healthy, 125 incipient, 125 developed)
using Python 3.12, PyTorch 2.13.0+cpu, `kaiwu==1.4.4`, `epochs=80`, `hidden=48`,
`cd_k=3`, `lr=0.005` (~4.2 s training time on CPU):

| Anomaly Score | ROC-AUC | PR-AUC | F1 (val thresh) | Cohen's $d$ | Incipient AUC | Developed AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GBRBM Free Energy (`marginal_energy`)** | **0.8265** | 0.8651 | 0.7362 | **1.17** | 0.6617 | **0.9912** |
| **GBRBM Recon MSE (1-step)** | **0.8433** | **0.8739** | 0.7510 | — | **0.6927** | **0.9939** |
| PCA Recon Error (95% var, 30 PCs) | 0.8239 | 0.8715 | **0.7562** | — | 0.6633 | 0.9844 |

Key takeaways:
- Across **3 seeds** (`42, 43, 44`), GBRBM Free Energy achieves mean `ROC-AUC = 0.8133`
  (`0.8265 / 0.8204 / 0.7930`, `Cohen's d = 1.16`), while the 30-PC linear subspace PCA
  baseline reaches `0.8456` on this synthetic band-limited spectrum. Both are reported
  transparently: linear PCA directly measures orthogonal residual energy on white-noise
  bands, whereas GBRBM additionally learns a full continuous generative model whose
  Bernoulli hidden partition maps directly to an Ising matrix for quantum/SA sampling.
- On **developed** outer-race faults, GBRBM Free Energy achieves **0.9912 ROC-AUC**
  and **100% recall** at the validation-tuned threshold.
- Run `train_vibration_gbrbm.py` to generate `metrics.json` and the 300 DPI 2×2
  diagnostic figure (`gbrbm_vibration_fault_summary.png`) covering Welch spectra,
  free-energy training convergence, test score distributions, and ROC curves.
