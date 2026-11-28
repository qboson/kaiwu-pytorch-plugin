# Node classification with GCN and a KPP RBM

**Languages:** [English](README.md) | [中文](README_ZH.md)

This example predicts a label for each node in a single graph. A sparse,
trainable GCN provides the main classifier. An optional residual branch uses
KPP's `RestrictedBoltzmannMachine` to learn a sampled energy representation.
The default workflow runs on CPU without a Kaiwu SDK license or quantum hardware.

## Run

Run from the repository root, using a supported Python version and CPU PyTorch
as described in the installation guide. This example adds no dependencies.

```bash
python -m pip install .
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -m example.node_classification.train \
  --dataset sbm --epochs 50 --seeds 0 1 2
```

`sbm` generates a small homophilic stochastic-block graph offline. It checks
the training workflow; its accuracy is not a Cora benchmark.

For Cora, download the pinned plain-text files and run five model seeds:

```bash
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -m example.node_classification.train \
  --dataset cora --download --epochs 200 --patience 50 --seeds 0 1 2 3 4 \
  --output example/node_classification/results/cora.json
```

Downloads are opt-in and cached under `example/node_classification/data/`.
The loader verifies SHA256 hashes from the pinned
[tkipf/pygcn Cora mirror](https://github.com/tkipf/pygcn/tree/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora).
It parses text, keeps original node IDs, and never loads pickles or extracts archives.
Existing files can be supplied with `--data-dir PATH` without `--download`.

## Models and objective

| Method | Classifier | Auxiliary sampled energy term |
|---|---|---|
| `gcn` | Two graph-convolution layers | None |
| `gcn-rbm-no-cd` | Same GCN plus KPP RBM residual head | None |
| `gcn-rbm` | Same GCN plus KPP RBM residual head | CD-k by default |

Both RBM methods have identical architecture, parameter count and initialization.
The residual readout starts at zero, leaving the direct GCN classification path
available throughout training. This comparison separates sampled RBM training
from the effect of adding a representation branch.

The GCN uses symmetric `D^-1/2 (A + I) D^-1/2` normalization. Reverse/duplicate
citations and self-loops count once, and message passing uses sparse matrices.
Its first hidden representation is projected to visible probabilities `p`.
KPP's differentiable hidden mean `sigmoid(p W + b_hidden)` feeds the residual
readout, so supervised gradients reach the GCN, projection and RBM couplings.

```text
loss = cross_entropy(training_node_logits, training_node_labels)
     + cd_weight * (mean E(positive_states) - mean E(negative_states))
E(v, h) = -v·b_visible - h·b_hidden - vᵀWh
```

The energy and objective come directly from KPP. Positive visible states are
Bernoulli observations of **training-node** probabilities. Default CD-k
alternates KPP's exact visible/hidden Bernoulli conditionals; hidden conditional
means reduce variance in the final energy estimates. These states are detached:
the auxiliary term updates RBM parameters, while cross entropy trains the
whole classifier. An owned Gibbs RNG preserves the dropout stream across the
matched RBM comparisons. CD-k approximates the likelihood gradient; its energy
difference is not a calibrated negative log-likelihood value.

`--cd-weight`, `--cd-steps`, `--embedding` and `--rbm-hidden` control this branch.
The default RBM has 16 visible and 16 hidden variables, independently of the
number of graph nodes. The graph stays in classical sparse PyTorch.

## Evaluation protocol

Cora has 2,708 nodes, 1,433 features and seven classes. Features are row-normalized.
A fixed `--split-seed 42` selects 20 training nodes per class, 500 validation nodes
and 1,000 test nodes. Remaining nodes have no supervised loss. This custom
stratified split is different from the fixed Planetoid split.

All node features and edges participate in this **transductive** protocol.
Only training labels enter either training loss; validation cross entropy selects
the checkpoint and controls early stopping. Test accuracy is evaluated after
restoring that checkpoint. Model seeds change initialization/dropout/sampling,
while every method uses the same data split and training settings.

The JSON report contains each run's selected epoch, validation/test metrics,
sample count, parameter count, history and elapsed time, plus package versions
and dataset/split hashes. Summary standard deviations use the sample estimator.
Timing includes training, validation and final evaluation; it excludes installation,
data loading and model/optimizer construction. An RBM accuracy or speed advantage
is a hypothesis to evaluate, not an assumption of the example.

### Measured CPU/Gibbs comparison

With the Cora command above, split seed 42 and model seeds 0–4, on Python 3.12.3,
PyTorch 2.7.0+cpu, Kaiwu 1.4.4 and KPP 0.4.0, using one CPU thread:

| Method | Parameters | Test accuracy, mean ± sample std | Mean run time |
|---|---:|---:|---:|
| GCN | 92,231 | 79.70% ± 0.40% | 6.58 s |
| GCN + RBM, no CD | 93,678 | 78.24% ± 0.29% | 7.04 s |
| GCN + RBM, Gibbs CD-1 | 93,678 | 79.94% ± 0.77% | 7.17 s |

The complete 15-run command took 108.66 s, including startup/data loading, with
approximately 460 MiB peak resident memory. No other verification jobs from this
contribution ran concurrently. These are descriptive results on one custom split;
more splits/seeds and actual hardware measurements are needed to assess a general
accuracy or quantum-computing benefit.

## Optional Kaiwu software annealing

The `sa` option calls the real KPP `RBM.sample()` Ising conversion and gauge
decoding. Supply your Kaiwu SDK credentials through `KAIWU_USER_ID` and
`KAIWU_SDK_CODE`; they are used for activation and are not written to reports.

```bash
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -m example.node_classification.train \
  --dataset sbm --methods gcn-rbm --sampler sa --sa-reads 16 \
  --epochs 2 --seeds 0 --output example/node_classification/results/sa.json
```

Without credentials the CLI exits before an interactive SDK prompt. This mode
uses a local single-process annealer. Its negative states define an annealer-driven
energy surrogate rather than calibrated Boltzmann/CD-k sampling. Compare it
separately from Gibbs; actual returned sample counts are recorded. No GPU or CIM
results are claimed, and licensed SA sampling was not executed in this contribution.

## Tests and references

```bash
KPP_STATS_ENABLED=false OMP_NUM_THREADS=1 \
python -I -m pytest tests/test_node_classification.py -q -o addopts=''
```

Tests cover sparse normalization/permutation equivariance, ID mapping, split
isolation, exhaustive KPP conditional energies, end-to-end gradients, native
Ising sampler contracts, matched ablations and actual offline CLI training.
The controlled solver in the contract test is not a hardware validation.

The implementation is original and follows the repository's Apache-2.0 license.
No third-party source is vendored (0%). Existing dependencies provide tensor/GNN
operations (PyTorch, BSD-style license), RBM models (KPP, Apache-2.0), and optional
software annealing (Kaiwu SDK, its existing vendor license). Cora remains external
input obtained from the cited data mirror; no dataset files are committed.

- Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907).
- Hinton, [Training Products of Experts by Minimizing Contrastive Divergence](https://www.cs.toronto.edu/~hinton/absps/fastnc.pdf).
