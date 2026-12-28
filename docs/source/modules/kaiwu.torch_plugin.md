# 模块手册

## Module contents

```{eval-rst}
.. automodule:: kaiwu.torch_plugin
   :members:
   :undoc-members:
   :show-inheritance:
```

## AIFS QUBO and SDK energy conventions

Alternating Ising Feature Selection (AIFS) provides a feature-selection
wrapper for PyTorch models.

`QuadraticLinearSolver.solve(Q, l)` represents the binary objective
`0.5 * x.T @ Q @ x + l @ x`. Its public
`qubo_matrix_to_ising_matrix(U)` helper takes an upper-triangular QUBO coefficient
matrix and returns an upper-triangular spin coefficient matrix `M`. The positive
spin objective `s.T @ M @ s` equals the QUBO objective up to an additive constant,
where `x = (s[:-1] * s[-1] + 1) / 2`. Both global spin gauges encode the same
binary state. The local-search backend minimizes this positive objective.

Kaiwu SDK 1.3.1 evaluates its Hamiltonian as `-s.T @ J @ s`. AIFS therefore
submits `J = -(M + M.T) / 2` to SA and CIM. This preserves the QUBO energy
differences and supplies the symmetric matrix required by SA's single-spin
energy updates. CIM receives this conversion before precision adaptation and
variable splitting, so splitting penalties retain their intended sign.
Precision settings still control quantization; the conversion does not make a
heuristic solver exact.

## AIFS CIM Checkpoint Records

`FeatureSelectionWrapper` accepts CIM checkpoint options through
`solver_kwargs`; the same options are accepted by `kaiwu.torch_plugin.aifs.qubo.solve_qubo`.
For example, retain the records of a feature-selection job with:

```python
from torch import nn
from kaiwu.torch_plugin import FeatureSelectionWrapper

selector = FeatureSelectionWrapper(
    nn.Linear(4, 1),
    feature_dim=4,
    solver="kaiwu_cim",
    solver_kwargs={"save_dir": "checkpoints", "cleanup_records": False},
)
```

`save_dir` is a base directory. Each invocation writes its records to a unique
child directory, so existing files and records from other jobs remain intact.
When `save_dir` is omitted, the base is the current SDK checkpoint directory,
or `feature_selection_kaiwu_cim` in the system temporary directory if the SDK
has no checkpoint directory configured.

With the default `cleanup_records=True`, a successful solve, restoration and
spin validation remove only the current job directory. Set
`cleanup_records=False` to retain that directory. If optimizer construction,
solving, restoration or validation fails, including a restored solution with
invalid spins, the job's records remain available for inspection under either
setting. The prior SDK `CheckpointManager.save_dir` setting is restored after
success or failure. AIFS CIM calls in the same process serialize SDK optimizer
execution to keep this process-wide directory setting scoped to the current job.

## Hybrid SPQC proposal + coupled MCMC sampling

`kaiwu.torch_plugin.bm.hybrid_sampling` and `kaiwu.torch_plugin.bm.sampling_baselines`
combine an approximate SPQC (or other heuristic) sampler with exact Markov-chain
Monte Carlo. The solver output is used only as a proposal distribution: its
bias changes the meeting time and variance of the correction, never the
expectation of the final estimate.

### Gibbs kernels

- `DenseBitGibbsKernel(quadratic_coef, linear_bias, beta=1.0)` is a dense
  single-site heat-bath kernel for
  `E(x) = -b^T x - 0.5 x^T W x` with symmetric zero-diagonal `W`.
- `RBMBitGibbsKernel(weight, visible_bias, hidden_bias, beta=1.0)` is the
  block Gibbs kernel for a binary RBM in the same `{0, 1}` convention.
- `SparseBipartiteGibbsKernel(num_a, num_b, edge_a, edge_b, edge_weight, linear_bias, beta=1.0)`
  updates a bipartite sparse model in `O(|E|)` per sweep and scales to
  ten-thousand-variable instances.
- `as_gibbs_kernel(model, beta=1.0)` wraps a KPP Boltzmann machine or RBM.

All kernels expose `energy(states)`, `local_fields(states)`, `sweep(states, generator)`
and `coupled_sweep(states_x, states_y, generator)`. The coupled sweep is a
faithful coupling: both chains share their random uniforms and can meet.

### Unbiased estimation from a possibly biased proposal

`coupled_unbiased_estimate(kernel, states_x, states_y, statistic, max_sweeps, generator)`
takes `states_x` and `states_y` as two independent i.i.d. draws from the **same**
proposal distribution `mu` (for example two independent batches from an SPQC or
LSB proposal pool). The meeting time is `tau = inf{t >= 1 : X_t == Y_{t-1}}` and
the estimator

`H = f(X_0) + sum_{t=1}^{tau-1} (f(X_t) - f(Y_{t-1}))`

is exactly unbiased for `E_pi[f]` for every statistic and every common `mu`,
including a point mass or a biased approximate sampler. A pair that does not
meet within `max_sweeps` is marked `converged == False` and excluded from the
reported mean. Meeting times can be heavy-tailed, so prefer batch-means standard
errors over the naive within-batch `statistic_stderr` when reporting accuracy.

`proposal_states_from_solver(model, sampler)` turns solver bitstrings into
proposal states, and `ParallelTempering(kernels, seed).run(states, num_sweeps, swap_every)`
implements replica exchange over an arbitrary ladder of kernels.

### Baselines

- `TrajectoryTempering(kernels, seed).run(initial_states, num_sweeps, swap_every)`
  implements Parallel Trajectory Tempering over a sequence of kernels.
- `LangevinSimulatedBifurcation` implements the symplectic Langevin simulated
  bifurcation dynamics; build it from a model with
  `LangevinSimulatedBifurcation.from_model(model, sigma=..., step_size=..., seed=...)`
  or from a sparse bipartite kernel with
  `LangevinSimulatedBifurcation.from_bipartite_kernel(kernel, ...)`, then draw
  `sample(num_samples)`.
- `estimate_effective_temperature(states, kernel)` fits the conditional
  logistic model `P(x_i = 1 | x_{-i}) = sigmoid(beta * a_i)` by Newton
  iterations and returns `(beta_eff, beta_stderr)`.

```python
import torch
from kaiwu.torch_plugin import (
    DenseBitGibbsKernel,
    LangevinSimulatedBifurcation,
    TrajectoryTempering,
    coupled_unbiased_estimate,
    estimate_effective_temperature,
)

torch.manual_seed(0)
num_nodes = 8
coupling = torch.randn(num_nodes, num_nodes)
coupling = 0.5 * (coupling + coupling.T)
coupling.fill_diagonal_(0.0)
bias = 0.1 * torch.randn(num_nodes)
kernel = DenseBitGibbsKernel(coupling, bias, beta=1.0)

# states_x and states_y must be independent draws from the same proposal mu.
# Here mu is a point mass; with an SPQC solver both batches come from its pool.
states_x = torch.zeros(64, num_nodes)
states_y = torch.zeros(64, num_nodes)
result = coupled_unbiased_estimate(
    kernel,
    states_x,
    states_y,
    statistic=lambda x: x.sum(dim=-1),
    max_sweeps=200,
    generator=torch.Generator().manual_seed(1),
)
print(result.statistic_mean, result.meeting_times.float().mean())

# Langevin simulated bifurcation proposal and its effective temperature.
lsb = LangevinSimulatedBifurcation(coupling, bias, sigma=1.0, seed=2)
samples = lsb.sample(256)
beta_eff, beta_se = estimate_effective_temperature(samples, kernel)

# Parallel trajectory tempering over a small inverse-temperature ladder.
ladder = [DenseBitGibbsKernel(coupling, bias, beta=b) for b in (0.5, 1.0)]
initial = torch.zeros(2, 32, num_nodes)
states, acceptance = TrajectoryTempering(ladder, seed=3).run(
    initial, num_sweeps=20, swap_every=1
)
```
