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

## MAIFS simulated annealing seeds

For `solve_qubo(..., solver="sa")` and `FeatureSelectionWrapper(solver="sa")`,
`random_state` defaults to `0` and is passed to the SDK optimizer as `rand_seed`.
For example, use `solver_kwargs={"random_state": 17}` on the wrapper to seed its
SA calls. MAIFS does not reseed NumPy's global RNG. With SDK 1.3.1 and the default
`process_num=1`, an integer seed selects a local optimizer RNG, preserving the
caller’s NumPy random stream on both successful and failed solver calls.

An explicit SDK `rand_seed` takes precedence over `random_state`; other SDK
optimizer options also keep their supplied values. This includes
`rand_seed=None`, which asks SDK 1.3.1 to choose a seed from NumPy's global RNG.
SDK multi-process execution may also reseed that global RNG. These explicitly
requested SDK behaviors are preserved, so the random-stream guarantee applies
to single-process calls with an integer seed.
