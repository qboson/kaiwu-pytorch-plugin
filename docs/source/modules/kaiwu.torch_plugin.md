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

## AIFS Mask Derivative Computation and Update Options

`FeatureSelectionWrapper.compute_mask_derivatives` and `update_mask` support
`hessian_mode` values `"full"`, `"diagonal"`, and `"first_order"`. For
second-order modes (`"full"` and `"diagonal"`), the mask Hessian is computed
in vectorized VJP chunks (`hessian_chunk_size`, a positive integer). If a
wrapped model contains layers whose double-backward does not support PyTorch's
batched VJP (`is_grads_batched=True`, such as `torch.nn.GroupNorm` or custom
`torch.autograd.Function` layers without `vmap` batching rules), AIFS retains
the autograd graph and falls back automatically to sequential per-row VJPs so
the exact Hessian is preserved.

Update-stability options are validated at construction and call time:
`cardinality_penalty` must be finite and non-negative, `ema_decay` must lie in
`[0, 1)`, `max_support_changes` must be a non-negative integer, and
`hessian_chunk_size` must be a positive integer.
