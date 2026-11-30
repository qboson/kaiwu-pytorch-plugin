# Continuous-Feature Anomaly Detection with GBRBM

This example demonstrates how to use `GaussianBernoulliRestrictedBoltzmannMachine` (`gbrbm.py`) from `kaiwu-torch-plugin` to model continuous real-valued tabular features and detect anomalies without anomaly labels during training.

## Overview

Unlike standard binary RBMs that require discrete inputs, a Gaussian-Bernoulli RBM (GBRBM) models continuous visible units coupled with binary hidden units:

1. **One-class training**: Using the `scikit-learn` breast cancer dataset (30 continuous features), benign samples are treated as normal data and standardized using statistics fitted only on the normal training split.
2. **Energy-based learning**: The GBRBM is trained via Contrastive Divergence (`positive_phase_energy_expectation` minus negative-phase energy) using either built-in Gibbs sampling (`--sampler gibbs`, default, zero setup) or Kaiwu SDK `SimulatedAnnealingOptimizer` (`--sampler sa`).
3. **Dual anomaly scoring**: Test samples are scored by both analytical marginal free energy (`model.marginal_energy(x)`) and continuous reconstruction MSE (`infer_from_gaussian` -> `infer_from_bernoulli(..., no_random=True)`).

## Quick Start

Run with the default local Gibbs sampler (no external download or license required):

bash
python example/gbrbm_anomaly_detection/gbrbm_anomaly.py


Run with Kaiwu SDK Simulated Annealing sampler (requires Kaiwu SDK authorization):

bash
python example/gbrbm_anomaly_detection/gbrbm_anomaly.py --sampler sa


### Key Arguments

- `--hidden`: Number of Bernoulli hidden units (default: `16`)
- `--epochs`: Number of training epochs (default: `40`)
- `--batch-size`: Mini-batch size (default: `32`)
- `--lr`: Adam learning rate (default: `5e-3`)
- `--sampler`: Negative-phase sampler backend, `gibbs` or `sa` (default: `gibbs`)
- `--seed`: Random seed for reproducibility (default: `42`)
- `--no-plot`: Skip saving the visualization PNG

## Reference Results

With default settings (`--sampler gibbs --epochs 40 --hidden 16 --seed 42`):

| Scoring Method | ROC-AUC | PR-AUC |
| :--- | :---: | :---: |
| Marginal Free Energy (`marginal_energy`) | 0.9640 | 0.9856 |
| Reconstruction MSE | 0.9523 | 0.9809 |

Training reconstruction MSE decreases from `1.0622` (epoch 1) to `0.4388` (epoch 40), and a summary plot is saved to `example/gbrbm_anomaly_detection/outputs/gbrbm_anomaly_results.png`.

## Running Tests

bash
python -m pytest tests/test_gbrbm_anomaly_example.py
