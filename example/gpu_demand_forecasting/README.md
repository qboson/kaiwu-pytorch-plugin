# KPP-Native Probabilistic Time-Series Forecasting

This example builds a conditional Restricted Boltzmann Machine (CRBM) on top
of KPP's `RestrictedBoltzmannMachine` and uses it to forecast four-horizon
probabilities for a synthetic GPU-demand series. It is a compact, runnable
demonstration of the method and KPP interfaces, not a trained production model
or a claim about real GPU or quantum advantage.

## Quick start

Install KPP in the normal repository environment first:

```bash
# from the repository root
python -m pip install .
```

Then run the complete synthetic workflow:

```bash
cd example/gpu_demand_forecasting
python run_demo.py
python run_demo.py --calibrate
```

The demo generates synthetic hourly data, fits its condition scaler and DDA-H
residual codec on training origins only, trains `ConditionalRBM` with KPP's
energy-difference objective, draws conditional Gibbs forecast samples, decodes
physical demand atoms, and reports CRPS, MAE, 80% interval coverage/score and
interval width. It also computes a minimal Persistence residual baseline. The
printed metrics are real computations on the synthetic split; the method is not
required to beat Persistence on this demonstration data.

Tests live in the repository's top-level test flow:

```bash
# from the repository root
python -m pytest tests/test_gpu_demand_forecasting_example.py -v
```

### Dependencies and license boundary

- Python 3.10+ and the KPP repository dependencies (NumPy, PyTorch, and the
  `kaiwu` package declared by KPP's requirements) are required for normal KPP
  imports. The `kaiwu` **package** must be installed even though no license or
  solver call is needed for the default Gibbs demo.
- The default `run_demo.py` path and all automatic tests need **no** customer
  data, pretrained weights, Kaiwu license, network access or paid solver call.
- Real Kaiwu SA/CIM use requires the installed SDK and whatever account,
  license, project or local configuration that solver requires; it is only
  attempted when a user explicitly constructs and passes a sampler.
- Optional dependencies such as ETS, LSTM baselines, historical assets and
  research audit systems are not part of this example.

## What the example does

1. `config.py` is the single source for GPU profiles, windows, condition
   dimensions (`18 * window + 11`), model dimensions, causal train/validation/
   test origin ranges and default hyperparameters. The default demo uses one
   profile (`A100-P00`, window 12, condition dimension 227).
2. `data.py` creates synthetic hourly GPU demand/workload arrays and builds
   Condition-R1 vectors. The scaler and DDA-H codec are fitted on train only;
   validation is used for optional calibration fitting and test for reporting.
3. `encoding.py` constructs the four-horizon DDA-H residual grid, maps physical
   state codes to seven-bit reflected Gray words, and decodes demand as
   `max(0, anchor + centre)`.
4. `model.py` implements `ConditionalRBM(RestrictedBoltzmannMachine)`.
5. `training.py` trains with CD-k conditional Gibbs and Visible-RB hidden
   expectations using KPP's `objective` plus `torch.optim.SGD`.
6. `sampling.py` owns the single conditional block-Gibbs implementation used
   by both training and prediction, plus the optional KPP sampler adapter.
7. `forecasting.py` decodes samples, builds empirical per-horizon PMFs
   (merging duplicate clamped demand atoms) and scores predictions.
8. `metrics.py` contains the basic CRPS/Pinball/interval/coverage metrics;
   `calibration.py` contains the compact optional QAC monotone marginal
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
  delegate to the KPP parent implementation. Conditions may be batched as
  `[B,C]` or broadcast from `[1,C]`.
- `get_hidden(..., condition=c, bernoulli=False)` returns the detached
  full-state `[v, h_prob]` used as a Visible-RB sufficient statistic. Training
  detaches both positive and negative hidden expectations before calling
  `model.objective(...)`, so autograd differentiates the energy difference
  through the model parameters but not through the conditional expectation.
- `conditioned_rbm(condition)` folds `A(c)` and `B(c)` into a detached KPP
  `RestrictedBoltzmannMachine`. This lets KPP's own `get_ising_matrix()` and
  `sample(sampler)` handle Ising construction and auxiliary-spin decoding;
  the example does not reimplement Ising matrices or spin decoding.
- KPP's full `BoltzmannMachine.gibbs_sample` is not used: it updates single
  nodes and cannot apply an external continuous condition. The bipartite
  conditional block Gibbs update lives in one place, `sampling.py`.

## Optional Kaiwu SA/CIM access

The default path never imports a solver or requests a license. To use a
Kaiwu solver explicitly, build it lazily and pass it through KPP's sampler
contract:

```python
from gpu_forecasting.sampling import build_kaiwu_sampler, sample_with_kpp_sampler

sampler = build_kaiwu_sampler("sa", size_limit=16)  # explicit external solver
states = sample_with_kpp_sampler(model, condition, sampler)
visible_bits = states[:, :model.num_visible]
```

`build_kaiwu_sampler("cim", save_dir="/path/to/cache", precision=8)` is the
minimal CIM entry point; it uses the installed Kaiwu SDK and any license or
project configuration required by that SDK. A supplied sampler is responsible
for its own solve budget/access controls. Fake-sampler tests verify KPP's
`get_ising_matrix`/`solve` contract and gauge decoding; they are contract tests
and do not establish real SA/CIM sampling quality. Optimization-solver output
is labeled as coming from the supplied sampler, not as verified strict
Boltzmann i.i.d. samples.

## Scope and limitations

- The default synthetic Gibbs workflow is deterministic from the configured
  seeds and uses CPU/NumPy/PyTorch only; it does not reproduce historical
  frozen RNG trajectories or historical GPU forecasting results.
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
- The synthetic metrics illustrate software correctness only and are not
  evidence about real GPU demand performance, production readiness or quantum
  advantage.
