# KPP QVAE MNIST Image Generation

<!-- Modified: document the standalone offline CPU classifier entry. -->
<!-- Modified: document original class labels and explicit output-width validation. -->

This directory provides a Quantum Variational Autoencoder (Q-VAE)
implementation for image generation on the MNIST dataset using
`kaiwu-pytorch-plugin`. The workflow covers training a Q-VAE whose latent
prior is an RBM sampled by the Kaiwu SDK (classical SA or quantum CIM),
generating new digit images, evaluating generation quality with FID, and
using the learned latent representations for downstream classification.

## Dependencies

To install KPP from this checkout with the example dependencies, run this command from the repository root.

```bash
python -m pip install . -r requirements/requirements_example.txt
```

If you already have a compatible KPP installation, include your installed PyTorch version in the command to keep pip from upgrading it. This example keeps PyTorch 2.7.0.

```bash
python -m pip install -r requirements/requirements_example.txt "torch==2.7.0"
```

For a custom CPU or CUDA build, install the matching TorchVision build from the same PyTorch index first. PyTorch 2.6.0 pairs with TorchVision 0.21.0.

The notebooks additionally use `pandas`, `tqdm`, `pillow`, `imageio`, and
`gif` (the latter only for the training-evolution animation). Install them
if they are missing:

```bash
pip install pandas tqdm pillow imageio gif
```

## License Activation

The run script (`run_pipeline.py` / `run_pipeline.sh`) and the notebooks
gate on a Kaiwu SDK license automatically: a valid cached license is
reused and reported as `[license] OK (cached)`; when no cache is found,
the notebooks prompt for the credential pair inside the cell and the
script prompts in the terminal, both reported as
`[license] OK (activated)`. Non-interactive runs (CI, piped stdin) stop
with activation instructions instead of a raw SDK error. One-time
interactive activation from the repository root also works:

```bash
python example/license_activate.py
```

or export `USER_ID` / `SDK_CODE` before running (see
`docs/source/getting_started/installation.md`, section "Kaiwu SDK
Configuration & License").

## File Structure

```text
qvae_mnist/
├── model/
│   ├── config.py                  # Config: unified hyperparameters
│   ├── model.py                   # MnistQVAE (RBM-based latent prior)
│   ├── networks.py                # BasicEncoder / BasicDecoder
│   └── feature_extractor.py       # FeatureExtractor (latent 'q' / 'zeta')
├── trainer/
│   ├── trainer.py                 # Trainer: data loading, training loop, saving
│   └── model_tuner.py             # ModelTuner: optimizers and training steps
├── utils/
│   ├── loadMNIST.py               # MNIST / Fashion-MNIST / KMNIST loaders
│   ├── helpers.py                 # generation, t-SNE and FID evaluation helpers
│   ├── logging.py
│   └── exception.py
├── downstream/
│   ├── classifier.py              # MLPClassifier on Q-VAE features
│   └── pipeline.py                # get_full_pipeline: sklearn pipeline
├── train_qvae.ipynb               # Train + generate + FID evaluation
├── train_qvae_classifier.ipynb    # Train + feature extraction + MLP classification
├── run_pipeline.py                # Command-line entry: QVAE + MLP pipeline
└── run_pipeline.sh                # Example CLI invocation
```

## Classify existing features without the quantum SDK

The downstream MLP also accepts feature arrays that you already have. This
classifier-only workflow does not import the quantum SDK or construct a QVAE.
It still uses the example's plotting and image-helper dependencies:

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy scikit-learn tqdm matplotlib pandas gif imageio pillow 'torchmetrics[image]'
cd example/qvae_mnist
```

For example, this small CPU workflow uses synthetic feature arrays and an
existing output directory. Select a noninteractive backend before importing
the classifier when no display is available:

```python
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import numpy as np
from downstream import MLPClassifier

features = np.array([[-1.0, -0.5]] * 12 + [[1.0, 0.5]] * 12, dtype=np.float32)
labels = np.array([0] * 12 + [1] * 12, dtype=np.int64)
output = Path("classifier_output")
output.mkdir(exist_ok=True)
classifier = MLPClassifier(
    input_dim=2, hidden_dims=[4], output_dim=2, device="cpu",
    epochs_mlp=2, batch_size_mlp=8, lr_mlp=0.01, random_state=7,
    save_path=str(output),
)
classifier.fit(features, labels, validation_split=0.25)
predictions = classifier.predict(features)
probabilities = classifier.predict_proba(features)
```

Labels may be strings or nonconsecutive integers. `predict` returns the original
labels, and column `i` of `predict_proba` corresponds to `classifier.classes_[i]`.
Set `output_dim` to the number of distinct training labels. Its default remains
10; `fit` now raises `ValueError` before training if that width does not match
the observed class count.

`fit` writes a model checkpoint and a training-curve PNG to `save_path`.
Import `MLPClassifier` explicitly for this workflow. Requesting
`get_full_pipeline` (including through `from downstream import *`) loads the
real QVAE pipeline and still requires its quantum SDK dependencies. Sampler
creation through `init_qvae_sampler` likewise retains the genuine SDK requirements.

## Datasets

`name` supports `mnist` (default), `fashion-mnist`, and `kmnist`; the data
is downloaded automatically to `data_path` on first use.

## Training

Run the notebooks from inside `example/qvae_mnist/` (they import the local
`model`, `trainer`, `utils`, and `downstream` packages).

### Option A: Notebook

1. **Train the Q-VAE** — open `train_qvae.ipynb` and run the cells. This
   trains `MnistQVAE` for the configured number of epochs, saves
   reconstructions and the training curve, optionally produces a final
   t-SNE plot (`run_tsne=True`) and a training-evolution animation
   (`generate_animation=True`), then generates a grid of new images and
   evaluates the FID score.
2. **Train Q-VAE + downstream classifier** — open
   `train_qvae_classifier.ipynb`. It trains the Q-VAE, extracts latent
   features (`feature_type='q'`), trains an MLP classifier on them, and
   reports test accuracy; the last cell runs the same workflow through the
   end-to-end `get_full_pipeline()`.

### Option B: Command Line

```bash
python run_pipeline.py \
  --model-type QVAE \
  --name mnist \
  --data-path ./data \
  --batch-size 256 \
  --epochs 10 \
  --lr 8e-4 \
  --bm-lr 8e-4 \
  --sampler-type sa \
  --loss-type bernoulli \
  --feature-type q \
  --mlp-hidden-dims 256 128 \
  --mlp-output-dim 10 \
  --mlp-lr 8e-5 \
  --mlp-epochs 100 \
  --compute_energy
```

`bash run_pipeline.sh` is equivalent to the command above.

## Outputs

Results are written under `--output-dir` (or
`./output/<TYPE>_<timestamp>` by default):

```text
qvae_training_curve.png          # Train/test loss curves
reconstruction_epoch_*.png       # Original vs reconstructed images (every ~10% of epochs)
QVAE_t-SNE_epochs_*.png          # t-SNE of the latent space (when --run-tsne)
qvae_training_evolution.gif      # t-SNE animation over epochs (notebook)
qvae_energy_by_class.png         # BM energy distribution per class (when --compute_energy)
final_QVAE                       # Final model checkpoint
generated_x.png                  # Grid of generated images (notebook)
fid_results.txt                  # FID evaluation result (notebook)
results.json                     # Config + losses, or test accuracy (CLI)
```

## Evaluation

- **Generation quality (FID)**: `train_qvae.ipynb` computes the FID score
  between generated and real test images (flattened 28x28 inputs) using
  `torchmetrics` and writes the result to `fid_results.txt`.
- **Classification accuracy**: `train_qvae_classifier.ipynb` and
  `run_pipeline.py` report the test accuracy of the MLP classifier trained
  on Q-VAE latent features.

## Key Parameters

```text
--name                 Dataset: mnist / fashion-mnist / kmnist (default: mnist)
--data-path            Where to store/download data (default: ./data)
--num-latent-units     Latent dimensionality, split half/half into RBM
                       visible/hidden units (default: 256)
--dist-beta            Exponential smoothing scale for latent samples (default: 10.0)
--kl-beta              KL weight (default: 1e-6)
--sampler-type         sa or cim (default: sa)
--loss-type            bernoulli or mse (default: bernoulli)
--weight-decay         Weight decay (default: 0.01)
--batch-size           Batch size (default: 256)
--epochs               Number of epochs (default: 50; notebooks use 10)
--lr                   VAE learning rate (default: 8e-4)
--bm-lr                RBM learning rate (default: 8e-4)
--use-cuda             Enable CUDA when available
--feature-type         Latent features used downstream: q or zeta (default: q)
--run-tsne             Generate a final t-SNE plot after training
--compute_energy       Compute and plot per-class BM energies
--mlp-hidden-dims      MLP classifier hidden dims (default: 256 128)
--mlp-output-dim       MLP output dim (default: 10)
--mlp-lr / --mlp-batch-size / --mlp-epochs / --mlp-weight-decay
                       MLP classifier training hyperparameters
```
