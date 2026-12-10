# Continuous-Feature Missing-Value Imputation with GBRBM

This example demonstrates how to train a
`GaussianBernoulliRestrictedBoltzmannMachine` (`GBRBM`) on correlated continuous
sensor readings and recover missing measurements via clamped conditional
inference.

## Method

1. **Standardized multi-modal continuous data**: Synthetic correlated sensor
   observations are split into train and test sets and standardized using
   training-split statistics only.
2. **Contrastive training**: The GBRBM minimizes the difference between the
   positive-phase expected energy (`positive_phase_energy_expectation`) and the
   negative-phase energy of samples drawn via `model.sample(sampler)`.
3. **Clamped conditional imputation**: Given a partially observed vector,
   missing entries are initialized to `model.mu`, observed entries remain
   clamped, and missing entries are iteratively refined via
   `infer_from_gaussian(..., binarize=False)` followed by
   `infer_from_bernoulli(..., no_random=True)`.

## Quick Start

Run completely offline (uses the bundled `LocalMetropolisIsingSampler`, no
extra dependencies beyond PyTorch and NumPy):

    python example/gbrbm_imputation/imputation.py

Run with Kaiwu Simulated Annealing (requires an activated Kaiwu SDK license):

    python example/gbrbm_imputation/imputation.py --sampler sa

Run unit tests:

    python -m unittest -v tests/test_gbrbm_imputation.py
