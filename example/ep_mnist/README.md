# Equilibrium propagation on MNIST

## EPIC-CIM and equilibrium propagation

In [EPIC-CIM: Training Convolutional Neural Networks on a Coherent Ising Machine via Equilibrium Propagation](https://arxiv.org/abs/2607.16271),
Yin et al. (2026) study how to train a convolutional network when a sampler
selects both discrete features and class predictions. The energy rewards
agreement between hidden spins and convolutional responses, couples hidden
spins to class spins, and penalizes violations of the one-hot constraint.

Equilibrium propagation (EP) holds the weights fixed and solves two Ising
problems for the same image. In the **free phase**, the network predicts a
class without seeing the label. In the **nudged phase**, a term weighted by
`beta` favors the target class. Couplings between output and hidden spins
let the label influence the hidden features. Changes in spin correlations
between phases guide weight updates without differentiating through the sampler.

## How the example maps to a coherent Ising machine (CIM)

Each `EPConv2d` channel contributes 8 × 8 hidden spins. With 10 class spins
in `EPLinear`, the 8- and 12-channel models use 522 and 778 model spins,
respectively. `output_penalty` controls the one-hot penalty. PyTorch holds
the sampled states fixed and differentiates the energy difference divided by
`beta` with respect to the model parameters.

The script uses Kaiwu simulated annealing (SA). To run both phases on a CIM,
pass a CIM sampler to `equilibrate` as shown below.

```python
import kaiwu as kw
from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation

conv = EPConv2d((1, 28, 28), out_channels=12, kernel_size=7, stride=3)
model = EquilibriumPropagation([conv, EPLinear(conv.out_features, 10)], output_penalty=1.0)

cim = kw.cim.CIMOptimizer(task_name="ep_mnist", wait=True, task_mode="OPTIMIZATION")
sampler = kw.cim.PrecisionReducer(cim, precision=8)
free = model.equilibrate(inputs, sampler)
nudged = model.equilibrate(inputs, sampler, targets, beta=2.0)
```

## Setup and execution

Use Python 3.10+, Kaiwu SDK, PyTorch, and torchvision (see the
[repository README](../../README.md) for supported version ranges).
Initialize your SDK license locally before running Kaiwu simulated annealing.

```sh
python -m pip install -e .
python -m pip install -r example/ep_mnist/requirements.txt
python example/ep_mnist/train_mnist.py --device cuda --conv --channels 12 --output-penalty 1.0 --crop --normalize --optimizer adam --lr 0.0008 --beta 2.0 --batch-size 64 --sa-t0 20 --sa-alpha 0.92 --sa-iterations 30 --limit-train 20000 --epochs 6 --data-dir data --output-dir runs/ep-conv12-cuda
```

Use `--device cuda:N` to select a GPU (or `--device cpu` to run on CPU).
For a quick check, add `--limit-train 20 --limit-eval 20`.
Use `--validation-only` for tuning without loading or evaluating the test set.

The split reserves 5000 of the 60000 official training images for validation;
the 10000 official test images are evaluated after the final epoch.
`--split-seed` controls the split separately from `--seed`.

## Model and outputs

`EquilibriumPropagation` supports both convolutional (`--conv`, `EPConv2d` with
kernel 7, stride 3) and fully connected (`EPLinear`, default `784-128-10`)
networks with discrete ±1 spins. Each batch runs free and nudged phases;
PyTorch differentiates their energy difference. Prediction uses the last
layer's fields from the free-phase state.

For convolutional EP with full-graph Kaiwu SA above 90% accuracy on the
official 10000 MNIST test set, enable the squared one-hot output penalty
(`--output-penalty 1.0`), digit center-cropping and standardization
(`--crop --normalize`), and Adam (`--optimizer adam`).

```sh
python example/ep_mnist/train_mnist.py --device cuda --data-dir data --evaluate runs/ep-conv12-cuda/checkpoint.pt --output-dir runs/ep-evaluation
```

Always use a new output directory. Each epoch saves `checkpoint.pt` and
`summary.json` (`summary_conv.json` for convolution). Evaluation restores model
configuration and sampler settings, takes the device from the command line,
and writes `evaluation.json`. Checkpoints support evaluation, not training resume.

### Plot a local training run

After the first epoch, use Matplotlib to plot the completed epochs from
`summary_conv.json` (convolutional) or `summary.json` (fully connected).
This works offline, including for `--validation-only` runs.

```sh
python example/ep_mnist/plot_training_history.py runs/ep-conv12-cuda/summary_conv.json --output-dir runs/ep-conv12-cuda/plots
```

`training_history.png` shows training and validation accuracy as percentages.
`training_history.csv` keeps the original fractions for each epoch. The final
test accuracy, when available, stays in the summary.

To try the plot with Matplotlib alone, use the bundled CPU run from the repository root.

```sh
python example/ep_mnist/plot_training_history.py example/ep_mnist/reference_results/ep-full-cpu/summary.json --output-dir runs/ep-cpu-preview
```

## Reference results

Kaiwu SA results on the official 10,000-image MNIST test set:

| Model / Source | Spins | Training setup | Test accuracy |
| --- | ---: | --- | ---: |
| `EPConv2d` (12 ch, 768-10, Kaiwu SA) | 778 | `output_penalty=1.0`, crop + normalize, Adam (`lr=0.0008`), 20k train, 6 epochs | **90.37%** |
| `EPConv2d` (8 ch, 512-10, Kaiwu SA) | 522 | `output_penalty=1.0`, crop + normalize, Adam (`lr=0.0005`), 60k train, 15 epochs | **90.30%** |
| `EPConv2d` (8 ch, 512-10, Kaiwu SA) | 522 | `output_penalty=1.0`, crop + normalize, Adam (`lr=0.001`), 20k train, 20 epochs | **90.21%** |
| `EPLinear` (784-128-10, Kaiwu SA) | 138 | SGD (`lr=0.05`), 55k train, 3 epochs | **90.30%** |

The three convolutional runs used `beta=2.0` and 30, 25, and 20 iterations
per temperature, respectively. The 12-channel run used `--sa-alpha 0.92`.

[EPIC-CIM](https://arxiv.org/html/2607.16271v1) reports **92.32% ± 0.37%**
test accuracy with all 60,000 MNIST training images (Table 1 and Section 3.2).
The separate 14-bit hardware experiment used 1,000 training images and 100
test images and achieved **91%** (Section 3.3). The SA runs above use the
official 10,000-image test set, so the hardware result is not directly comparable.

`EquilibriumPropagation.equilibrate` batches Ising local-field construction,
transfers candidate spins as `int8`, and performs gauge decoding and layerwise
candidate scoring on the model device.

Excluding solver time, the RTX 3060 achieved a **1.20×** speedup over a
single CPU thread on the 12-channel model and **1.35×–1.97×** on the
three-layer models (`Conv16-512-10` and `Linear 784-512-256-10`).
The benchmark used 2,048 samples, a batch size of 64 and one candidate per sample.

![Kaiwu SA convolutional EP test accuracy on MNIST](../../docs/_static/ep-mnist/training_curves.png)

[Per-epoch CSV](../../docs/_static/ep-mnist/training_curves.csv) ·
[Reference summaries and provenance](reference_results/)

Run the following command from the repository root to regenerate the plot
and CSV from the [convolutional results](reference_results/ep-conv-sa/summary.json).

```sh
python example/ep_mnist/plot_reference_results.py --output-dir docs/_static/ep-mnist
```
