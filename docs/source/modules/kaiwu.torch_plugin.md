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

## DBN inference precision

For built and trained `UnsupervisedDBN` models, NumPy inputs to `forward` and
`transform` are converted to each RBM's current parameter dtype and device.
`reconstruct` and `reconstruct_with_rbm` align inputs and hidden states with the
selected RBM's weights before computing reconstructions and per-sample errors.
This supports already-built models converted with PyTorch `double`, `half` or
`bfloat16`, including stacks whose layers use different dtypes.

All four methods keep their NumPy outputs. Hidden features retain the dtype and
precision supplied by the RBM's `get_hidden` implementation. An RBM returning
float32 states still limits hidden-state precision to float32. Reconstruction
outputs follow the selected parameter dtype. NumPy cannot represent BF16, so
only BF16 results are exported as float32. This conversion does not alter model
parameters. An empty trained stack retains its original float32 NumPy output.
