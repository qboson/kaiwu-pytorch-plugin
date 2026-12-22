# KPP-Native Probabilistic Time-Series Forecasting

This example extends KPP's `RestrictedBoltzmannMachine` into a conditional
Restricted Boltzmann Machine (CRBM) for four-horizon probabilistic forecasting
on synthetic GPU-demand data. It is a compact, runnable demonstration of the
model and KPP interfaces, not a production model or a claim about real GPU
performance or quantum advantage.

## Quick start

Install KPP in its normal repository environment first (from the repository
root):

```bash
python -m pip install .
```

Then run the complete synthetic workflow:

```bash
cd example/gpu_demand_forecasting
python run_demo.py
python run_demo.py --calibrate
```

`run_demo.py` generates synthetic hourly data, fits the condition scaler and
DDA-H residual codec on training origins only, trains `ConditionalRBM` with
KPP's energy-difference objective, draws conditional Gibbs forecast samples,
decodes physical demand atoms, and reports CRPS, MAE, 80% interval
coverage/score and interval width against a minimal Persistence baseline. The
metrics are real computations on the synthetic split; CRBM is not required to
beat Persistence on this data. Pass `--calibrate` to fit the optional QAC map
on validation origins and report calibrated test metrics. An explicit `--seed`
overrides the data, training and sampling seeds together; omitting it keeps
each configuration object's default seed.

Run the tests from the repository root:

```bash
python -m pytest tests/test_gpu_demand_forecasting_example.py -v
```

### Dependencies and license boundary

- KPP's `pyproject.toml` requires Python `>=3.10,<3.15` excluding `3.11.*`
  and `3.13.*` (Python 3.10, 3.12 or 3.14). The normal KPP dependency set
  declared in `requirements/requirements.txt` (NumPy, PyTorch, and the `kaiwu`
  package) is required for imports.
- The `kaiwu` **package** must be installed because KPP's public package
  imports use it. Importing KPP or `kaiwu` may load available Kaiwu modules as
  part of package initialization.
- The default `run_demo.py` path and automatic tests do **not** instantiate or
  call a real solver, request a license, use business data, or make paid
  solver calls. They run CPU/NumPy/PyTorch only.
- Optional Kaiwu SA/CIM solving is explicit: it requires the installed SDK,
  and for CIM an authorized project/account and configured checkpoint cache.
  Only a user-supplied sampler invokes external solving.

## What the example does

1. `config.py` is the single source for GPU profiles, windows, condition
   dimensions (`18 * window + 11`), the fixed 4-horizon/7-bit DDA-H geometry,
   model options, causal train/validation/test origin ranges and default
   hyperparameters. The default demo uses one profile (`A100-P00`, window 12,
   condition dimension 227).
2. `data.py` creates synthetic hourly GPU demand/workload arrays and builds
   Condition-R1 vectors. The scaler and DDA-H codec are fitted on train only;
   validation is used for optional calibration fitting and test for reporting.
3. `encoding.py` constructs the four-horizon DDA-H residual grid, maps physical
   state codes to seven-bit reflected Gray words, and decodes demand as
   `max(0, anchor + centre)`.
4. `model.py` implements `ConditionalRBM(RestrictedBoltzmannMachine)` and a
   small Exact marginal diagnostic.
5. `training.py` trains with CD-k conditional Gibbs and Visible-RB hidden
   expectations using KPP's `objective` plus `torch.optim.SGD`.
6. `sampling.py` owns the single conditional block-Gibbs implementation used
   by both training and prediction, plus the optional KPP sampler adapter.
7. `forecasting.py` decodes samples, builds empirical per-horizon PMFs
   (merging duplicate clamped demand atoms) and scores predictions.
8. `metrics.py` contains basic CRPS/Pinball/interval/coverage metrics;
   `calibration.py` contains the optional compact QAC monotone marginal
   calibrator; `baselines.py` contains the minimal Persistence baseline.

## How KPP is extended and reused

`ConditionalRBM` directly inherits `kaiwu.torch_plugin.RestrictedBoltzmannMachine`:

- KPP owns the registered parameters `quadratic_coef` (`W`, shape `[V,H]`) and
  `linear_bias` (`[a,b]`, shape `[V+H]`), device synchronization, parameter
  clipping, the base Hamiltonian, Ising conversion and sampler decoding.
- The subclass adds only the condition projections
  `visible_condition_coef` (`U`, `[V,C]`) and `hidden_condition_coef`
  (`V`, `[H,C]`) and the required conditional methods.
- Energy convention:

  ```text
  E(v, h | c) = -A(c)^T v - B(c)^T h - v^T W h
  A(c) = a + U c,   B(c) = b + V c
  ```

  With `condition=None`, `forward`, `get_hidden`, `get_visible` and `objective`
  delegate to KPP's implementation. Conditions may be batched as `[B,C]` or
  broadcast from `[1,C]`.
- `get_hidden(..., condition=c, bernoulli=False)` returns the detached
  full-state `[v, h_prob]` used as a Visible-RB sufficient statistic. Training
  detaches both positive and negative hidden expectations before calling
  `model.objective(...)`, so autograd differentiates the energy difference
  through model parameters but not through the conditional expectation.
- `conditioned_rbm(condition)` folds `A(c)` and `B(c)` into a detached KPP
  `RestrictedBoltzmannMachine`. This lets KPP's own `get_ising_matrix()` and
  `sample(sampler)` handle Ising construction and auxiliary-spin decoding;
  the example does not reimplement Ising matrices or spin decoding.
- KPP's full `BoltzmannMachine.gibbs_sample` is not used: it updates single
  nodes and cannot apply an external continuous condition. The bipartite
  conditional block Gibbs update lives in one place, `sampling.py`.

## Optional Kaiwu SA/CIM access

The following continuous example trains the model and reuses the same fitted
scaler to build a single-origin condition. The external solver is chosen
explicitly; substitute either branch with your installed SDK and access
configuration. `solver_kind = "sa"` is used as the default variable value so
the example can be read end to end, while real SA/CIM execution still requires
the corresponding solver prerequisites.

```python
from gpu_forecasting.data import build_condition
from gpu_forecasting.forecasting import decode_bits_to_demand
from gpu_forecasting.sampling import build_kaiwu_sampler, sample_with_kpp_sampler
from run_demo import run_demo

# Train the demo model and retrieve the same fitted scaler/codec.
result = run_demo(verbose=False)
model = result["model"]
prepared = result["prepared"]
profile = prepared.profile

# Build one single-origin condition through the train-fitted scaler.
origin = int(prepared.test.origins[0])
raw_condition = build_condition(
    prepared.series, origin, profile.name, profile.window
)
condition = prepared.preprocessor.transform(raw_condition)  # [C], single row
anchor = float(
    prepared.series.target[origin, prepared.series.gpu_order.index(profile.name)]
)

# Choose one explicit external solver (installed Kaiwu SDK and access needed).
solver_kind = "sa"
if solver_kind == "sa":
    # Local simulated annealing; explicit local solver budget.
    sampler = build_kaiwu_sampler("sa", size_limit=16)
else:
    # Remote CIM: task_name is required; configure an authorized project and
    # checkpoint cache. wait=True blocks/polls until completion; wait=False
    # returns a task handle configured with the polling interval.
    sampler = build_kaiwu_sampler(
        "cim",
        task_name="gpu_demand_forecast",
        wait=True,
        interval=6,
        project_no="<your-project-id>",
        save_dir="/path/to/kaiwu-cache",
        precision=8,
    )

# KPP constructs the condition-folded Ising matrix, calls sampler.solve and
# decodes the auxiliary spin; only the external solve step comes from sampler.
states = sample_with_kpp_sampler(model, condition, sampler)
decoded = decode_bits_to_demand(
    states[:, :model.num_visible], prepared.codec, anchor
)
print(decoded["values"].shape)  # [n_reads, 4]
```

CIM notes: `task_name` is required by `CIMOptimizer`; `project_no` selects the
authorized CPQC project when required; `save_dir` sets the Kaiwu checkpoint
cache directory; `wait=True` waits for completion with polling `interval`
(minimum 5 seconds in the installed SDK) while `wait=False` returns before the
remote task completes; `precision=8` optionally wraps the solver with KPP's
`PrecisionReducer`. `build_kaiwu_sampler("cim")` without a task name raises a
clear `ValueError` before constructing a solver. The local SA branch uses
`SimulatedAnnealingOptimizer`; real SA/CIM use requires the installed SDK and
the account/license/project configuration that solver requires.

A supplied sampler is responsible for its own solve budget and access
controls. Fake-sampler tests verify KPP's `get_ising_matrix`/`solve` contract
and gauge decoding; they are contract tests and do not establish real SA/CIM
sampling quality. Optimization-solver output is labeled as coming from the
supplied sampler, not as verified strict Boltzmann i.i.d. samples.

## Scope and limitations

- The synthetic Gibbs workflow is deterministic from the configured seeds and
  does not imply reproduction of any external dataset or model trajectory.
- The DDA-H codec requires training residuals spanning enough negative and
  positive support for its fixed tail states; the synthetic generator is sized
  to satisfy this, and `construct_ddah` raises a clear error otherwise.
- QAC calibrates marginal horizon distributions only, preserves existing
  physical atoms and does not define a joint distribution. Its discrete PIT
  coincidence tolerance guards ULP-scale float roundoff between decoded atoms
  and observations.
- Exact hidden-state enumeration in `ConditionalRBM.exact_marginal_gray` is a
  small-state diagnostic (`2**H` states; 256 for `H=8`), not the default
  prediction backend.
- Synthetic metrics illustrate software correctness only and are not evidence
  about real GPU demand performance, production readiness or quantum
  advantage.
