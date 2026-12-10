# 模块手册

## Module contents

```{eval-rst}
.. automodule:: kaiwu.torch_plugin
   :members:
   :undoc-members:
   :show-inheritance:
```

## MAIFS QUBO and SDK energy conventions

`QuadraticLinearSolver.solve(Q, l)` represents the binary objective
`0.5 * x.T @ Q @ x + l @ x`. Its public
`qubo_matrix_to_ising_matrix(U)` helper takes an upper-triangular QUBO coefficient
matrix and returns an upper-triangular spin coefficient matrix `M`. The positive
spin objective `s.T @ M @ s` equals the QUBO objective up to an additive constant,
where `x = (s[:-1] * s[-1] + 1) / 2`. Both global spin gauges encode the same
binary state. The local-search backend minimizes this positive objective.

Kaiwu SDK 1.3.1 evaluates its Hamiltonian as `-s.T @ J @ s`. MAIFS therefore
submits `J = -(M + M.T) / 2` to SA and CIM. This preserves the QUBO energy
differences and supplies the symmetric matrix required by SA's single-spin
energy updates. CIM receives this conversion before precision adaptation and
variable splitting, so splitting penalties retain their intended sign.
Precision settings still control quantization; the conversion does not make a
heuristic solver exact.

## Mask learning with different input sample layouts

`FeatureSelectionWrapper` accepts keyword-only `input_batch_axis=0` to identify
independent input samples during `compute_mask_derivatives` and `update_mask`.
The same configuration applies to automatic updates in `fit_weights`.
`input_feature_axis` identifies selectable features; these two axes must be
different when collecting derivative batches. Neither axis is inferred from
dimension sizes. Targets always use a leading sample dimension `(batch, ...)`.

| Input layout | `input_feature_axis` | `input_batch_axis` |
| --- | --- | --- |
| `(batch, features)` | `-1` | `0` (default) |
| `(features, batch)` | `0` | `1` or `-1` |
| `(batch, features, steps)` | `1` | `0` (default) |
| `(features, batch, steps)` | `0` | `1` or `-2` |

For example, wrap a model that accepts `(features, batch)` inputs and returns
batch-first predictions with `FeatureSelectionWrapper(model, feature_dim=3,
input_feature_axis=0, input_batch_axis=1)`. Each loader item supplies those inputs
and batch-first targets with the same sample count.

Input batches are counted, concatenated, and truncated along the configured
sample axis. `max_samples` selects the first observations yielded by the loader,
including a partial final batch; it does not truncate features or time steps.
Different batches can have different sample counts. Negative sample axes count
backwards from the input tensor's last dimension and must be in its dimension
range. Invalid sample axes, coincident sample/feature axes, scalar targets, and
unequal input/target sample counts raise `ValueError` during derivative collection.
These batch requirements do not restrict `apply_mask` or `forward` on a single
feature vector. Existing positional constructor arguments remain unchanged.
