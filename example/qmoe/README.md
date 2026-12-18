# QMoE routing on a multi-regime classification task

[中文](README_ZH.md) | [English](README.md)

How evenly do experts share the work when one input regime is more common than
the others? This example trains the same sparse PyTorch classifier twice.
Greedy Top-k chooses experts independently for each observation. QMoE chooses
routes jointly for up to eight observations at a time. Both evaluate exactly
`top_k` experts per observation.

## Quick start

From the repository root, install the plugin and run the CPU comparison. The
example generates its data in memory and needs no additional packages.

```sh
python -m pip install .
python example/qmoe/qmoe_routing_example.py --sampler compare --epochs 10
python example/qmoe/qmoe_routing_example.py --sampler local --out-json runs/local.json
```

| `--sampler` | Routing and solver |
| --- | --- |
| `compare` (default) | Run `greedy` and `local` on the same splits with identical initial weights and minibatch order. Print both columns. |
| `greedy` | Independent Top-k gate (`use_ising=False`). |
| `local` | License-free Ising local search. From each of four seeded spin assignments, flip the spin with the largest positive gain until no single flip improves the objective. |
| `sa` | Kaiwu `SimulatedAnnealingOptimizer` running locally. Activate the SDK license before running. |
| `cim` | Kaiwu `CIMOptimizer` with an 8-bit `PrecisionReducer`. Requires a licensed account, network access and hardware quota. The SDK waits for each result and uses `qmoe_cim_checkpoints/` in the working directory. |

```sh
python example/qmoe/qmoe_routing_example.py --sampler greedy
python example/qmoe/qmoe_routing_example.py --sampler sa --epochs 1
python example/qmoe/qmoe_routing_example.py --sampler cim --epochs 1
```

At batch size 32, one epoch with final evaluation calls the Ising sampler 112
times (48 training chunks, then 48 training and 16 validation chunks for
evaluation). This count matters for CIM queue time and quota.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--epochs` | 15 | Passes through the training split |
| `--batch-size` | 32 | Observations per minibatch |
| `--num-experts` | 4 | Number of available experts |
| `--top-k` | 2 | Experts selected per observation |
| `--balance-penalty` | 1.0 | Weight on the per-expert load penalty |
| `--coupling-strength` | 0.5 | Scale of the learned expert-pair interaction |
| `--seed` | 42 | Seed for data generation, model initialization, shuffle and local/SA sampling |
| `--device` | `cpu` | PyTorch device, one of `cpu`, `cuda`, `auto`. Ising matrices are built on the CPU. |
| `--out-json` | omitted | Write metrics under `greedy` and/or `ising`. Each result identifies its sampler. |

## Task and routing objective

The label is one of three equally spaced directions. A sensor sees that direction
rotated by a mounting angle of −40°, −15°, 20° or 40°. The four regimes occur in
a 5:1:1:1 ratio in both splits. Each observation contains the rotated direction
as two coordinates of radius 2 and two unit-circle coordinates for the mounting
angle. Independent Gaussian noise (standard deviation 0.2) perturbs all four
coordinates. The seed generates 384 training and 128 fresh validation examples.
A `QMoELayer` with 4→16→4 GELU experts feeds a linear three-class head. Both
routes train with cross-entropy and Adam at learning rate 0.015.

For a chunk of $T$ observations and $E$ experts, let $z_{te}\in\{0,1\}$ select
expert $e$ for token $t$, $p_{te}$ be its softmax gate probability, and $k$ be
`top_k`. The router minimizes the following QUBO, up to an additive constant.

$$
-\sum_{t,e}p_{te}z_{te}
+\lambda_c\sum_t\left(\sum_e z_{te}-k\right)^2
+\lambda_b\sum_e\left(\sum_t z_{te}-Tk/E\right)^2
+\gamma\sum_t\sum_{e<f}J_{ef}z_{te}z_{tf}.
$$

The cardinality penalty has weight $\lambda_c=4$. The balance penalty
$\lambda_b$ targets $Tk/E$ assignments per expert. The symmetric, zero-diagonal
matrix $J$ learns pairwise preferences scaled by $\gamma$. The router decodes
Ising samples, keeps the lowest-energy candidate and repairs any cardinality
violations before dispatch. Selected experts share the output according to
their renormalized gate weights.

## Measured CPU comparison

The 10-epoch `compare` command above used seed 42 and the remaining defaults on
a Core i5-12600KF, Windows, Python 3.12.14, PyTorch 2.15.0+cpu (one compute
thread), NumPy 2.5.5 and Kaiwu 1.4.4.

| Metric | Greedy Top-k | QMoE (local) |
| --- | ---: | ---: |
| Training accuracy | 100.00% | 100.00% |
| Validation accuracy | 100.00% | 100.00% |
| Training cross-entropy | 0.00015 | 0.00092 |
| Validation cross-entropy | 0.00086 | 0.00270 |
| Validation expert loads (0 through 3) | [87, 0, 41, 128] | [64, 64, 64, 64] |
| Load CV | 0.75138 | 0.00000 |
| Normalized routing entropy | 0.72618 | 1.00000 |
| Active experts / all experts | 3/4 | 4/4 |
| Total wall time (s) | 0.33503 | 0.68025 |
| Sampler time within total (s) | 0.00000 | 0.09245 |

Accuracy and loss use the final weights. Load metrics count all $128k$ validation
assignments. CV is the population standard deviation divided by mean load. For
expert shares $q_e$, normalized entropy is $-\sum_{q_e>0}q_e\log q_e/\log E$.
Lower CV and higher entropy indicate a more even distribution. Wall time covers
training and both final evaluation passes. Solver time sums calls to `solve`
over those same passes. Model setup and process startup precede the timer.

At this seed both classifiers predicted all 128 held-out labels correctly.
Joint routing split the 256 assignments evenly and took 0.34522 s longer.
The accuracy and timing measurements describe this synthetic task and local solver.
