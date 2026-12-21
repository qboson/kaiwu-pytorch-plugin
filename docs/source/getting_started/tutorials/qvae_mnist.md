# Q-VAE: Quantum Variational Autoencoder on MNIST

> This tutorial combines [Section 4.2: Restricted Boltzmann Machine](../../theoretical-foundations/kpp-theoretical-foundations-bm-restricted.md) with the VAE framework. It replaces the Gaussian prior of a standard VAE with a quantum Boltzmann machine (QBM) and trains the resulting Q-VAE on MNIST for both image generation and representation learning. Building on the [Quick Start](../quickstart.md) training loop, this tutorial adds the encoder–decoder structure and the KL term between the encoder posterior and the QBM prior.

## Overview

By the end of this tutorial you will be able to:

- Understand how a QBM prior replaces the Gaussian prior in a VAE
- Train a Q-VAE on MNIST and generate reconstructed images
- Extract learned representations and evaluate them on a downstream classification task
- Visualize the latent space with t-SNE

## Running the Example

See the [MNIST example installation instructions](https://github.com/qboson/kaiwu-pytorch-plugin/tree/main/example/qvae_mnist#dependencies).

**Run**:

```bash
cd example/qvae_mnist
python run_pipeline.py --epochs 50 --run-tsne
```

Or use the interactive notebooks:

```bash
jupyter notebook train_qvae.ipynb            # train and generate
jupyter notebook train_qvae_classifier.ipynb  # representation learning + classification
```

**Key files**:

- `run_pipeline.py`: end-to-end entry (load data → train Q-VAE → optional t-SNE)
- `model/networks.py`: `BasicEncoder` / `BasicDecoder`
- `trainer/trainer.py`: `Trainer.train` — surrogate-objective optimization loop
- `downstream/classifier.py`: `MLPClassifier.fit` — downstream classifier on learned representations

## How It Works

A standard VAE uses a Gaussian prior $p(\mathbf{z})$ and an encoder $q_\phi(\mathbf{z}|\mathbf{x})$. A Q-VAE replaces the Gaussian prior with a QBM:

```
x (image)  →  Encoder  →  z (latent)  →  QBM prior p(z)  →  Decoder  →  x_recon
```

The three components are:

- **Encoder**: maps the input image $\mathbf{x}$ to the approximate posterior $q_\phi(\mathbf{z}|\mathbf{x})$, parameterized by a neural network.
- **QBM prior**: models the latent distribution $p_\theta(\mathbf{z})$ using a quantum Boltzmann machine instead of a Gaussian.
- **Decoder**: maps the latent sample $\mathbf{z}$ back to data space, reconstructing the input as a Bernoulli distribution.

### Training objective and metric scope

The implementation optimizes a reconstruction term, a weighted KL gradient surrogate, and weight decay. The surrogate is the batch-mean energy difference between the positive and negative phases minus the posterior entropy; the negative-phase energy is used to estimate the training gradient, and no `log Z` is computed. The returned value is therefore not a real KL divergence and cannot be read as a negative ELBO. For two binary latent variables with identical uniform prior and posterior, the true KL is 0 while the surrogate is `-2 * log(2)`, approximately -1.3863; a negative value does not indicate a numerical failure.

For the default binary BM without self-couplings, if the negative-phase samples do come from the current model distribution, the batch-mean surrogate equals the batch-mean true KL minus the prior entropy. That prior entropy changes with the BM parameters and is not a fixed constant. Early stopping on this loss selects the optimum of the surrogate objective only; it does not establish optimality of the likelihood or of a normalized ELBO. Small models may enumerate all states to compute `log Z` as an independent check, and reconstruction metrics should be reported separately for large models.

The QBM prior is trained using the same positive/negative phase as an RBM: positive phase from the encoder samples, negative phase from QBM sampling. The sampler can be switched between `sa` (classical simulated annealing) and `cim` (quantum CIM) via the `--sampler-type` flag — the rest of the pipeline is unchanged.

---

## Quick Start

The steps below condense `example/qvae_mnist/train_qvae.ipynb` with imports omitted; the notebook is the interactive walkthrough, and `python run_pipeline.py --epochs 50 --run-tsne` is the equivalent end-to-end script (it also trains the downstream classifier).

**1. Build the config.** The `Config` object holds the dataset name, data path, model type, and training hyperparameters in one place.

```python
config = Config(
    model_type="QVAE",
    name="mnist",               # "mnist" / "fashion-mnist" / "kmnist"
    data_path="./data",
    batch_size=256,
    num_epochs=10,
    lr=1e-3,
    num_train_samples=60000,
    num_test_samples=10000,
    use_cuda=False,
)
```

**2. Train the Q-VAE.** `Trainer(config=config)` builds the model from the config; `train` returns the trained model and the per-epoch train/test losses. With `run_tsne=True` it additionally projects the 64-d latent space to 2-D (colored by digit) and records a training animation. The t-SNE plot is the first check that the QBM prior has learned a structured latent space.

```python
trainer = Trainer(config=config)
qvae_model, train_losses, test_losses = trainer.train(
    run_tsne=True, generate_animation=True, tsne_interval=5,
)
```

**3. Inspect the result.** A steadily decreasing surrogate objective (reconstruction + KL gradient surrogate) and a t-SNE with digit-separated clusters confirm training succeeded.

```python
print(f"final train loss: {train_losses[-1]:.4f} | test loss: {test_losses[-1]:.4f}")
```

**Evaluation beyond training.** Two downstream tasks complete the picture and are covered in dedicated sections instead of here:
- **Representation learning + classification**: train a classifier on the learned features (`train_qvae_classifier.ipynb`, or the end-to-end CLI `python run_pipeline.py --epochs 50 --run-tsne`), then report test accuracy — see *Key Code → §3 Downstream Classification on Learned Representations*.
- **Generation + FID**: `train_qvae.ipynb` samples new images from the QBM prior (`generate_qvae_images`, saved as a grid) and scores them against 10,000 real test images with FID — see *Training and Evaluation* below.

## Key Code

### 1. Model Configuration and Encoder/Decoder

The Q-VAE model uses a standard encoder-decoder architecture, with the QBM prior replacing the Gaussian prior in the latent space:

```{literalinclude} ../../../../example/qvae_mnist/model/networks.py
:pyobject: BasicEncoder
```

Key model details:
- Encoder: maps 784-d MNIST images to 64-d latent space
- Decoder: reconstructs images from latent samples
- QBM prior: trained with the same positive/negative phase as an RBM

### 2. Surrogate-Objective Training Loop

The `Trainer` class implements the surrogate-objective optimization loop, combining reconstruction loss with a KL gradient surrogate between encoder posterior and QBM prior:

```{literalinclude} ../../../../example/qvae_mnist/trainer/trainer.py
:pyobject: Trainer.train
```

Key training details:
- Optimizer: Adam with learning rate and weight decay from config
- Reconstruction loss: Bernoulli cross-entropy (or MSE for continuous data)
- KL term: pulls encoder posterior toward QBM prior
- Sampler: switch between SA and CIM via `--sampler-type` flag

### 3. Downstream Classification on Learned Representations

After training the Q-VAE, the encoder's hidden representations can be fed to a downstream classifier for supervised evaluation:

```{literalinclude} ../../../../example/qvae_mnist/downstream/classifier.py
:pyobject: MLPClassifier.fit
```

To generate from the prior, `generate_qvae_samples(model, dist_beta, n_images, batch_size)` draws binary BM samples and applies the same truncated exponential smoothing as training. Each zero bit uses the sampled noise and each one bit uses its reflection about 0.5. The helper returns exactly `n_images` rows of 784 pixels. Bernoulli output uses the training bias and sigmoid. MSE output uses the decoder values directly. The helper counts actual BM samples across calls and caps each decoder batch at `batch_size`. Both counts must be positive integers and `dist_beta` must be finite and positive. An empty sampler response raises an error. Numerical precision at very small rates follows the core `Exponential` implementation.

`generate_qvae_images(model, save_path, grid_size)` uses the same procedure in evaluation mode without gradient tracking. It writes `generated_x.png` from exactly `grid_size ** 2` images and accepts any positive integer grid size, including one.

## Training and Evaluation

- **Training curves**: `plot_training_curves` tracks reconstruction loss, KL gradient surrogate, and validation accuracy over epochs.
- **Latent space**: `t_SNE` reduces the 64-dim latent representation to 2-D, colored by digit class, revealing cluster structure.
- **Generated samples**: after training, the decoder can generate new images by sampling from the QBM prior and decoding.

## Case Studies

The Q-VAE architecture introduced here scales to larger biological and tabular datasets. See the [Case Studies section](index.md) for end-to-end pipelines built on this tutorial:

- [Q-VAE for Single-Cell Transcriptomics](qvae_cell.md): representation learning on scRNA-seq with UMAP and clustering evaluation.
- [Q-VAE for Energy-Supervised Anomaly Detection](qvae_anomaly.md): CleanEnergyQVAE with a free-energy scoring head on tabular benchmarks.

---

## Summary

- A Q-VAE swaps the Gaussian prior for a QBM, trained with the same positive/negative phase as an RBM.
- The training objective combines reconstruction loss with a KL gradient surrogate between the encoder posterior and the QBM prior; the surrogate is not a normalized KL or ELBO value.
- The sampler (SA vs CIM) can be switched without changing the rest of the pipeline.
- Learned representations can be fed to a downstream classifier, as in the RBM feature-learning tutorial.
