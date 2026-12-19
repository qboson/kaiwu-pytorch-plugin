# KPP QVAE Single-Cell Representation Learning

[简体中文](README_ZH.md)

This directory provides an implementation of QVAE-based single-cell representation learning using `kaiwu-pytorch-plugin`. The workflow includes reading a single-cell expression matrix, training a QVAE, extracting low-dimensional representations, computing UMAP, analyzing the energy distribution, and evaluating clustering quality using cell-type labels.

## Published single-cell benchmarks

The study used a CIM to sample the Boltzmann prior for QBM-VAE and evaluated the model on six datasets totaling over one million cells. The authors report a 20–30% improvement in scGraph on five datasets. This score measures how well the embedding preserves biological topology. The immune cell dataset was the exception.

![scGraph scores for QBM-VAE and comparison methods across six datasets, from Figure 3e](scgraph-benchmark.png)

On the immune cell dataset, the erythroid trajectory conservation scores were 0.995 for QBM-VAE and 0.993 for scVI. The top row below shows pseudotime, the middle row shows cell type, and the bottom row shows batch.

![Erythroid differentiation before integration and after integration with scVI or QBM-VAE, from Figure 4d](erythroid-trajectory.png)

Source: *Quantum-Boosted High-Fidelity Deep Learning*, Figures 3e and 4d. [Paper](https://arxiv.org/pdf/2508.11190)

## Data

The example dataset can be downloaded from:

https://www.kaggle.com/datasets/redwoodz/immune-data

## Dependencies

Run the install commands from the repository root. If you already have a compatible version of KPP, skip the first command.

```bash
python -m pip install .
python -m pip install anndata scanpy leidenalg scib-metrics scgraph-eval scikit-learn seaborn tqdm
```

On Apple Silicon macOS, run `export NUMBA_THREADING_LAYER=workqueue` before starting the example.

## License Activation

The notebooks (and any run scripts) gate on a Kaiwu SDK license
automatically: a valid cached license is reused and reported as
`[license] OK (cached)`; when no cache is found, the notebook prompts
for the credential pair inside the cell and a script prompts in the
terminal, both reported as `[license] OK (activated)`. Non-interactive
runs (CI, piped stdin) stop with activation instructions instead of a
raw SDK error. One-time interactive activation from the repository root
also works:

```bash
python example/license_activate.py
```

or export `USER_ID` / `SDK_CODE` before running (see
`docs/source/getting_started/installation.md`, section "Kaiwu SDK
Configuration & License").

## File Structure

```text
kpp_qvae/
├── models.py                  # QVAEEncoder / QVAEDecoder / CellQVAE
├── trainer.py                 # Data preparation, model construction, training loop, representation and energy extraction
├── visualization.py           # Training curves, UMAP, and energy plots
├── train_qvae_cell.py         # Command-line entry point
├── evaluate_benchmark.py      # Unified evaluation entry point
├── scripts/
│   ├── train.sh               # Current training command
│   ├── eval_clustering.sh     # Clustering evaluation command
│   └── eval.sh                # Comprehensive evaluation command
└── README.md
```

## Input preprocessing

`Trainer.adata_to_array` converts `AnnData.X` to a raw float32 matrix. Pass this
matrix to `Trainer.make_loaders`, which first splits the cell indices. With
`--loss-type bernoulli`, min-max scaling is fitted only on training cells if
that training range extends outside `[0, 1]`. The same transformation is used
for training, validation and full-data evaluation, with values clipped to
`[0, 1]`. Validation extrema therefore do not affect training inputs or the
training bias. The default `mse` mode does not rescale expression values.

## Training

The default data file is:

```text
../immune_processed.h5ad
```

The default observation fields are:

```text
batch_key = batch
labels_key = final_annotation
```

Run training:

```bash
bash scripts/train.sh
```

Quick check:

```bash
python train_qvae_cell.py \
  --epochs 1 \
  --sampler-type sa \
  --loss-type mse \
  --representation q \
  --output-dir ./outputs_smoke
```

Specify another dataset:

```bash
python train_qvae_cell.py \
  --data-path /path/to/data.h5ad \
  --epochs 100 \
  --output-dir ./outputs_custom
```

Use `--load-weights` with the matching model arguments, dataset and output directory
to export representations and energies from `immune_kpp_qvae_best.pth`. This mode
runs on the requested PyTorch device without creating a sampler or requiring a CIM
license.

## Outputs

The training script will generate the following files under `--output-dir`:

```text
immune_kpp_qvae_best.pth          # Best model weights
model_epoch*.pth                  # Intermediate weights saved according to --checkpoint-every
X_qvae.npy                        # QVAE representation matrix
immune_kpp_qvae.h5ad              # AnnData file with X_qvae and QVAE_Energy written into it
training_history.csv              # Training metrics
training_curves.png               # Loss / reconstruction / KL gradient surrogate curves
qvae_umap_labels_batches.png      # Cell-type and batch UMAP
qvae_energy_umap.png              # Energy UMAP
qvae_energy_by_celltype.png       # Energy distribution by cell type
```

The reconstruction and KL curves use the raw batch loss components before KL weighting or weight decay. Each `QVAE.loss` call refreshes `last_recon_loss` and `last_kl_loss` as detached scalar tensors for logging; the total loss used for optimization includes `kl_beta` and weight decay.

## Evaluation

The unified evaluation entry point is `evaluate_benchmark.py`. Use `--metrics` to select the evaluation items to run:

| Evaluation Method | Purpose                                                                                                                                                                 |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| clustering        | Leiden clustering metrics: ARI, AMI, NMI, Homogeneity, FMI. Higher is better.                                                                                           |
| classification    | Downstream cell-type classification using Logistic Regression.                                                                                                          |
| scib              | scIB biological conservation and batch-correction metrics, assessing whether the representation preserves cell-type structure while removing unnecessary batch effects. |
| scgraph           | scGraph graph-structure evaluation.                                                                                                                                     |
| dpt               | DPT pseudotime and trajectory consistency, assessing whether the representation can produce a reasonable ordering of cell development or state transitions.             |
| all               | Run all of the above evaluation items.                                                                                                                                  |

Run clustering evaluation only:

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --metrics clustering
```

Run classification evaluation:

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --metrics classification
```

Run multiple evaluation items:

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --batch-key batch \
  --metrics clustering,classification,scib,scgraph
```

Run DPT:

```bash
python evaluate_benchmark.py \
  --h5ad ./outputs/immune_kpp_qvae.h5ad \
  --rep-key X_qvae \
  --label-key final_annotation \
  --metrics dpt \
  --root-cell-type HSPCs
```

DPT reuses `X_pca` when available. Otherwise, the benchmark limits PCA to
50 components and requires fewer components than both the number of cells
and the number of selected genes. If `var["highly_variable"]` is present,
only marked genes count. The benchmark skips PCA if fewer than two components
are possible. If DPT succeeds without a PCA baseline, the report includes
the DPT count and omits the PCA comparison metrics.

`bash scripts/eval.sh` is equivalent to running `--metrics clustering`.

The results will be saved as corresponding CSV files and summarized into:

```text
<output_dir>/X_qvae_benchmark_summary.csv
```

## Key Parameters

```text
--latent-dim      Default: 256
--num-visible     Default: 128
--num-hidden      Default: 128
--sampler-type    sa or cim
--loss-type       Default: mse; options: mse or bernoulli
--representation  Default: q; options: zeta or q
--kl-beta         Default: 1e-5
--dist-beta       Default: 10.0
--lr              Default: 1e-4
--rbm-lr          Default: 1e-3
```

The legacy history keys `kl` and `neg_elbo` store the KL gradient surrogate and training objective, respectively. They are retained for CSV compatibility; neither is a normalized KL/ELBO estimate. Early stopping selects this training objective, not normalized likelihood.
