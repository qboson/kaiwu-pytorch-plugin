# Equilibrium propagation on MNIST

`EquilibriumPropagation` trains layered ±1-spin networks (`EPConv2d` or
`EPLinear`) by solving free and nudged Ising phases with a Kaiwu optimizer and
differentiating their energy difference in PyTorch.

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

kw.common.CheckpointManager.save_dir = "./tmp/ep_mnist"
cim = kw.cim.CIMOptimizer(task_name="ep_mnist", wait=True, task_mode="OPTIMIZATION")
sampler = kw.cim.PrecisionReducer(cim, precision=8)
free = model.equilibrate(inputs, sampler)
nudged = model.equilibrate(inputs, sampler, targets, beta=2.0)
```

## Signed nudging in the Python API

The MNIST command uses a positive coefficient. The underlying API also accepts
a negative coefficient for the nudged phase. For example, given an EP `model`,
a configured `sampler`, a batch `inputs`, and ±1 `targets`, a centered update
can average the positive- and negative-phase objectives:

```python
beta = 2.0
free = model.equilibrate(inputs, sampler)
positive = model.equilibrate(inputs, sampler, targets, beta=beta)
negative = model.equilibrate(inputs, sampler, targets, beta=-beta)
loss = (model.objective(inputs, free, positive, beta)
        + model.objective(inputs, free, negative, -beta)) / 2
loss.backward()
```

Both nonzero phases require targets. The coefficient must be finite, and
`objective` requires it to be nonzero. This example adds a third solve phase;
its accuracy and runtime depend on the sampler and problem.

## Quick start (Kaiwu SA)

Initialize your Kaiwu SDK license locally before running simulated annealing.

```sh
python example/ep_mnist/train_mnist.py --device cuda --conv --channels 12 --output-penalty 1.0 --crop --normalize --optimizer adam --lr 0.0008 --beta 2.0 --batch-size 64 --sa-t0 20 --sa-alpha 0.92 --sa-iterations 30 --limit-train 20000 --epochs 6 --data-dir data --output-dir runs/ep-conv12-cuda
```

Use `--device cuda` for CUDA model tensors (or `--device cpu`). The split
reserves 5000 training images for validation and evaluates the official 10000
test images after the final epoch. `--validation-only` skips the test set, and
`--evaluate` restores a checkpoint for evaluation rather than training resume.

## Reference results

Kaiwu SA results on the official 10,000-image MNIST test set:

| Model / Source | Spins | Training setup | Test accuracy |
| --- | ---: | --- | ---: |
| `EPConv2d` (12 ch, 768-10, Kaiwu SA) | 778 | `output_penalty=1.0`, crop + normalize, Adam (`lr=0.0008`), 20k train, 6 epochs | **90.37%** |
| `EPConv2d` (8 ch, 512-10, Kaiwu SA) | 522 | `output_penalty=1.0`, crop + normalize, Adam (`lr=0.0005`), 60k train, 15 epochs | **90.30%** |
| `EPConv2d` (8 ch, 512-10, Kaiwu SA) | 522 | `output_penalty=1.0`, crop + normalize, Adam (`lr=0.001`), 20k train, 20 epochs | **90.21%** |
| `EPLinear` (784-128-10, Kaiwu SA) | 138 | SGD (`lr=0.05`), 55k train, 3 epochs | **90.30%** |

[EPIC-CIM](https://arxiv.org/html/2607.16271v1) reports **92.32% ± 0.37%**
test accuracy with all 60,000 MNIST training images (Table 1 and Section 3.2).
The separate 14-bit hardware experiment used 1,000 training images and 100
test images and achieved **91%** (Section 3.3). The SA runs above use the
official 10,000-image test set, so the hardware result is not directly comparable.

`EquilibriumPropagation.equilibrate` batches Ising local-field construction,
transfers candidate spins as `int8`, and performs gauge decoding and layerwise
candidate scoring on the model device. Excluding solver time (`batch_size=64`,
`K=1`, RTX 3060), CUDA is **1.20x** faster than single-thread CPU on
`Conv 12ch (768-10)` and **1.35x–1.97x** faster on 3-layer networks under
3000 spins (`Conv16-512-10`, `Linear 784-512-256-10`).

![Kaiwu SA convolutional EP test accuracy on MNIST](../../../_static/ep-mnist/training_curves.png)

[Per-epoch CSV](../../../_static/ep-mnist/training_curves.csv)

Reference summaries are in `example/ep_mnist/reference_results/`.
Regenerate the figure and CSV from the repository root with:

```sh
python example/ep_mnist/plot_reference_results.py --output-dir docs/_static/ep-mnist
```
