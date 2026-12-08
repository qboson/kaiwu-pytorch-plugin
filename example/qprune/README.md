# Structured pruning on 8 × 8 digits

[中文版](README_ZH.md)

How much accuracy survives when half of an MLP's hidden units are removed?
This benchmark trains one 64–48–10 ReLU classifier on the handwritten digits bundled with
scikit-learn. It compares greedy activation-saliency pruning and Ising-coupled QPrune at
the same width. Each compressed classifier has two smaller, trainable PyTorch linear layers.

## Run from the repository root

```bash
python -m pip install .
python -m pip install -r example/qprune/requirements.txt
python example/qprune/qprune_digits_example.py --sampler compare --train-epochs 15 --finetune-epochs 5 --out-json digits.json
```

Once the dependencies are installed, `compare`, `local` and `greedy` run offline.
The script prints JSON. The optional `--out-json` saves the same report, including the
retained indices and unrounded accuracy fractions.

| `--sampler` | Selection |
| --- | --- |
| `compare` (default) | Train once and run both `greedy` and `local` on copies of those weights. |
| `greedy` | Keep the units with the largest activation norms. |
| `local` | Optimize the Ising matrix using seeded local search with eight starts and one- or two-spin flips. |
| `sa` | Use the Kaiwu SDK simulated annealer on the CPU. Requires an activated SDK license. |
| `cim` | Submit the Ising problem through the Kaiwu SDK's 8-bit precision reducer and wait for the remote result. Requires a licensed account, network access and CIM quota. |

To use the SDK samplers, activate the license once with `python example/license_activate.py`.
For example, run `python example/qprune/qprune_digits_example.py --sampler sa`.
To submit a CIM job, use `--sampler cim` in the same command.

| Other options | Default | Meaning |
| --- | ---: | --- |
| `--keep-ratio` | 0.5 | Fraction of hidden units to retain, strictly between 0 and 1. |
| `--redundancy-weight` | 0.6 | Nonnegative cost of keeping a correlated pair in QPrune. |
| `--train-epochs` / `--finetune-epochs` | 15 / 5 | Dense and compressed training epochs. Set fine-tuning to 0 for zero-shot evaluation alone. |
| `--seed` | 42 | Controls the data split, initialization, batch order and local or SA sampling. |
| `--device` | `cpu` | PyTorch device. Also accepts `cuda` and `auto` (CUDA when available). |
| `--out-json` | omitted | Output file path. |

## What QPrune selects

The stratified split has 1,437 training and 360 held-out test images. Pixels are divided
by 16. At initialization, 16 hidden units copy another 16 units' biases and start with
weights perturbed by Gaussian noise (standard deviation 0.01). All units then train
independently. This gives the network correlated features that can specialize.

Calibration uses only training images. For each hidden unit, $s_i$ is the L2 norm of its
pre-ReLU outputs divided by the largest such norm. $R_{ij}$ is the absolute Pearson
correlation of two units' pre-ReLU outputs. Let $x_i=1$ keep unit $i$ and let $k$ be the
requested width, rounded to the nearest integer and clipped to 1 through 47. QPrune minimizes

$$
E(x) = -\sum_i s_i x_i
       + \lambda \sum_{i<j} R_{ij} x_i x_j
       + 4\left(\sum_i x_i-k\right)^2 .
$$

Here $\lambda$ is `--redundancy-weight`. QPrune samples the Ising form of this QUBO and
repairs the selected mask to exactly $k$ units when needed. Greedy selects the top $k$
saliencies directly. For both masks, `prune_sequential_pair()` slices the first layer's rows
and the classifier's matching columns. Each smaller model is evaluated immediately, then
fine-tuned using the same batch order. Both training stages use Adam with batch size 64,
with learning rates 0.003 for dense training and 0.001 for fine-tuning.

## Measured CPU results

One run of the command above, seed 42, Intel Core i5-12600KF, one PyTorch CPU thread,
Python 3.12.14, PyTorch 2.15.0+cpu, scikit-learn 1.9.1 and Kaiwu 1.4.4.

| Model | Hidden width | Parameters | Linear FLOPs/image | Dense or zero-shot accuracy | After 5 fine-tuning epochs | Mean retained redundancy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 48 | 3,610 | 7,104 | 95.56% | — | — |
| Greedy | 24 | 1,810 | 3,552 | 75.00% | 92.78% | 0.3766 |
| QPrune (local) | 24 | 1,810 | 3,552 | 72.78% | 94.44% | 0.2365 |

Both compressed models remove 49.86% of parameters and 50% of hidden width and linear
FLOPs. FLOPs count a multiply and an add per linear weight per image, excluding bias and
ReLU operations. `mean_kept_redundancy` averages $R_{ij}$ over distinct retained pairs
at selection time. In this split QPrune retained less-correlated units. Greedy classified
eight more test digits correctly immediately after pruning. After fine-tuning, QPrune
classified six more correctly (340 versus 334 out of 360).
