**Language Versions**: [中文](README_ZH.md) | [English](README.md)

### Setup

From the repository root, run `python -m pip install .` to use the KPP version that ships with these examples. If you already have a compatible KPP version, keep it and follow the individual example’s instructions for any extra dependencies.

### Examples of BoltzmannMachine and RestrictedBoltzmannMachine

* `run_bm.py`: Demonstrates how to use the `BoltzmannMachine` class for model instantiation, sampling, objective function calculation, and parameter optimization. This is suitable for understanding the basic training workflow of a Boltzmann Machine, including sampling and gradient backpropagation.
* `run_rbm.py`: Demonstrates how to use the `RestrictedBoltzmannMachine` class for training, including hidden feature extraction, sampling, objective function calculation, and parameter optimization. This is suitable for understanding the typical application workflow of Restricted Boltzmann Machines.

Both scripts showcase the complete steps of model initialization, sampling, objective function calculation, gradient descent, and parameter updating. They can serve as quick-start references for working with Boltzmann Machine-related models.

* `run_exact_likelihood.py`: Verifies the exact likelihood gradient of `BoltzmannMachine` by CPU enumeration over all four states of a two-node model. It is a numerical check of the `objective` contract, not a training example.

### Q-Diffusion

`example/qdiffusion/` now splits into:
- `simple/`: minimal train and generate scripts
- `dplm/`: protein-case workflow utilities and adapter code

For details, see `example/qdiffusion/README.md`。
### QDEQ

`example/qdeq/simple/` trains a small iTransformer-style forecaster on ETTh1
whose encoder is one `QDEQ` layer, with the fixed point solved by Kaiwu
simulated annealing, CIM or the Anderson baseline. See
[example/qdeq/README.md](qdeq/README.md) for data and commands.

**Dependencies**

```
pandas
```

### Equilibrium Propagation

`example/ep_mnist/` trains ±1-spin equilibrium-propagation networks (`EPConv2d`
convolutional or `EPLinear` fully connected) on MNIST with Kaiwu simulated
annealing, including squared one-hot output penalty (`--output-penalty`),
preprocessing (`--crop --normalize`), Adam (`--optimizer adam`), and batched
GPU acceleration. For a quick check, use `--limit-train 20 --limit-eval 20`
with a separate `--output-dir`. See
[example/ep_mnist/README.md](ep_mnist/README.md) for commands and reference
results (>90% test accuracy).

**Dependencies**

```
torchvision
```

---

### Classification Task: Handwritten Digit Recognition

This section provides two complementary approaches for handwritten digit recognition using different neural network architectures, both demonstrating the power of unsupervised feature learning for classification tasks.

#### RBM-Based Classification

This example demonstrates how to use a Restricted Boltzmann Machine (RBM) for feature learning and classification on the handwritten digits dataset (Digits). It is intended for beginners to understand the application workflow of RBMs in image feature extraction and classification, and can serve as a foundation for more advanced experiments and extensions. The main contents include:

* **Data augmentation and preprocessing**: Splitting original 8x8 handwritten digit images before augmentation, shifting training images up, down, left, and right, and fitting MinMaxScaler on the augmented training set. Test images stay unaugmented and use the training scaling parameters;
* **RBM model training**: Implementing the `RBMRunner` class to encapsulate the RBM training process, with support for visualizing generated samples and weight matrices during training;
* **Feature extraction and classification**: After training, using the hidden-layer representations from the RBM as features for classification with logistic regression;
* **Visualization and analysis**: Supporting sample generation and weight visualization during training to help observe and evaluate the learning effects of the model.

Run the example via `example/rbm_digits/rbm_digits.ipynb`.

For details, see `example/rbm_digits/README.md`.

#### DBN-Based Classification

Building upon the RBM approach, this example demonstrates a complete Deep Belief Network (DBN) implementation with multiple RBM layers, offering more sophisticated feature learning and flexible training strategies. This implementation can be seen as a direct evolution of the RBM approach, demonstrating how stacking multiple RBMs enables learning increasingly abstract representations of the input data. The main contents include:

* **Hierarchical Feature Abstraction**: Each RBM layer learns to represent patterns in the activities of the layer below, creating features of features that capture increasingly abstract regularities in the data;
* **Unsupervised Pre-training**: Implementing the `DBNPretrainer` class for greedy layer-wise RBM training using contrastive divergence;
* **Dual Training Strategies**: 
  - *Fine-tuning Mode*: End-to-end backpropagation through the entire network after pre-training using `SupervisedDBNClassification`;
  - *Classifier Mode*: Traditional ML classifiers on DBN-extracted features;
* **Advanced Architecture**: PyTorch-based implementation with scikit-learn compatibility through `AbstractSupervisedDBN` base classes.

Run the example via `example/dbn_digits/supervised_dbn_digits.ipynb`.

Both digits examples hold out 20% of original images with `random_state=42` before augmenting the training set. The bundled Digits dataset yields 7,185 training rows and 360 original test images; translated siblings of training images cannot enter the test split.

For details, see `example/dbn_digits/README.md`.

**Dependencies**

```
scikit-learn
matplotlib
scipy
```

### Generation Task: Distribution Sampling Based on Boltzmann Machines (BM)

Boltzmann Machines (BMs) consist of fully connected units and can be trained in an unsupervised manner using methods such as Contrastive Divergence (CD). They are capable of generating new samples that closely match the statistical characteristics of the training data.

**Model Construction**:  
Train the BM jointly using Kullback–Leibler (KL) divergence and Noise-Contrastive Likelihood (NCL).

**Training Pipeline**:  
- Implement a `Trainer` class.  
- Integrate a learning rate scheduler.  
- Support distinct sampling strategies tailored to different phases of the sampling process (e.g., initial burn-in vs. final generation).

**Data Visualization**:  
Visualize the distribution of the generated samples to assess fidelity to the original data distribution.

Run the training script via `example/bm_generation/train_bm.ipynb`, and execute the sampling/testing script via `example/bm_generation/sample_bm.ipynb`.

**Dependencies**:
```text
kaiwu
pandas
matplotlib
```

---

### Generation Task: Q-VAE for MNIST Image Generation

This example demonstrates how to train and evaluate a Quantum Variational Autoencoder (Q-VAE) model on the MNIST handwritten digit dataset. It is intended for those who wish to understand the training, generation, and evaluation workflow of Q-VAE models, and can serve as a foundation for further research on generative models. The main contents include:

* **Data loading and preprocessing**: Standardized MNIST loading combined with flatten transform and GPU acceleration support;
* **Model construction**: Building the Q-VAE architecture, including encoder and decoder modules, as well as RBM-based latent variable modeling;
* **Training process**: Designing and implementing a full training loop with tracking of loss, Evidence Lower Bound (ELBO), KL divergence, and other metrics, along with checkpoint saving;
* **Generation capabilities**: Providing side-by-side visualization of original, reconstructed, and generated images for intuitive model evaluation.

Run the example via `example/qvae_mnist/train_qvae.ipynb`.

See the [MNIST example](qvae_mnist/README.md#dependencies) for installation.

---

### Representation Learning: Latent Feature Extraction and Classification

This extended example demonstrates how pre-trained Q-VAE representations can be leveraged for downstream classification tasks, embodying the core principle that "learning representations of the data that make it easier to extract useful information when building classifiers or other predictors" (Bengio, 2013). The main contents include:

* **Unsupervised Feature Learning**: Q-VAE encoder learns meaningful features without label supervision;
* **Transfer Learning**: Pre-trained representations enable efficient downstream task adaptation;
* **Multi-task Capability**: Same representations support both generation and classification;
* **Model Interpretability**: t-SNE visualization enables qualitative assessment of latent space structure, provides insights into class separation and cluster formation during training.

Run the example via `example/qvae_mnist/train_qvae_classifier.ipynb`.

See the [MNIST example](qvae_mnist/README.md#dependencies) for installation.

---

### Representation Learning: Q-VAE for Single-Cell Data

This example demonstrates QVAE-based single-cell representation learning. The workflow reads a single-cell expression matrix, trains a Q-VAE, extracts low-dimensional representations, computes UMAP, analyzes the energy distribution, and evaluates clustering quality against cell-type labels. Multiple downstream evaluations are supported (Leiden clustering, classification, scIB, scGraph, DPT).

Run the training via `example/qvae_cell/scripts/train.sh` (or `train_qvae_cell.py` with CLI options), and evaluation via `example/qvae_cell/evaluate_benchmark.py --metrics clustering,classification,scib,scgraph`.

For details, see `example/qvae_cell/README.md`.

**Dependencies**
```
anndata
scanpy
leidenalg
scib_metrics
scgraph
```

---

### Combinatorial Optimization: Quantum-Inspired Financial Portfolio Optimization

This example demonstrates cardinality-constrained Markowitz portfolio optimization using QUBO-to-Ising mapping (`kaiwu.torch_plugin._kaiwu_compat.qubo_matrix_to_ising_matrix`) and RBM market-regime scenario enhancement (`RestrictedBoltzmannMachine`), evaluated strictly out-of-sample under a chronological train/test split.

* **Zero Look-Ahead Data Pipeline**: Includes a deterministic multi-sector regime return generator (offline, zero downloads) and an optional local CSV returns/prices loader with strict chronological splitting.
* **Exact QUBO/Ising & RBM Enhancement**: Encodes Markowitz mean-variance plus cardinality penalty $\lambda(\sum_i x_i - K)^2$ into an equivalent Ising Hamiltonian (verified to `< 1e-14`), supports `local_sa` (offline), Kaiwu `sa`, and photonic `cim` backends, and optionally regularizes covariance via RBM scenario sampling.
* **Exact Optimality-Gap Benchmarking**: Compares Equal-Weight (`1/N`), Greedy Top-K Sharpe, Exact Brute-Force Optimal, QUBO-Ising, and QUBO-Ising + RBM on annualized return, volatility, Sharpe ratio, max drawdown, cardinality feasibility, and optimality gap.

Run the benchmark via:

```bash
python example/financial_portfolio/run_portfolio.py
```

For details, see [example/financial_portfolio/README.md](financial_portfolio/README.md).

**Dependencies**
```
Core plugin dependencies only (torch, numpy, kaiwu)
```
