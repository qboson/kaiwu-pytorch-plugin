# Boltzmann-machine sampling diagnostics with exact enumeration

**Language versions**: [English](README.md) | [中文](README_ZH.md)

This is a small, self-contained CPU example. It asks a narrow question: for a
Boltzmann machine whose distribution can be enumerated exactly, how close are
the states returned by KPP's public sampling interfaces to the target
Boltzmann law?

It is a numerical diagnostic, not a training example and not a benchmark of
CIM hardware. The SA settings below are an explicit schedule chosen for this
example; they are **not** KPP defaults. No quantum advantage is claimed.

The example makes concrete the caution in
[Simulated Annealing for Ising Models](../../docs/source/getting_started/tutorials/simulated_annealing.md):
an end-of-annealing configuration must not be treated automatically as an
unbiased Boltzmann sample. It also uses the effective-inverse-temperature
form discussed in
[Why Quantum? Revisiting the Sampling Bottleneck](../../docs/source/getting_started/tutorials/quantum_sampling_bottleneck.md).
The model is a fully connected `BoltzmannMachine`, following the BM/RBM
distinction in the [FAQ](../../docs/source/faq/faq.md).

## Run

Install KPP with its normal dependencies and configure a Kaiwu SDK license as
described in [Getting Started](../../docs/source/getting_started/index.md).
The script uses the same `ensure_license` helper as the other solver examples.
There are no extra dependencies and no data files to download.

From the repository root:

```bash
python example/bm_sampling_diagnostics/run_sampling_diagnostics.py
```

To keep a JSON record of the run:

```bash
python example/bm_sampling_diagnostics/run_sampling_diagnostics.py \
  --output-dir tmp/bm_sampling_diagnostics
```

The default run uses a classical CPU model and `SimulatedAnnealingOptimizer`.
No CIM machine, checkpoint directory, or GPU is needed.

## Protocol

* **Model.** `build_toy_model()` creates an eight-spin `BoltzmannMachine` on
  CPU. A CPU `torch.Generator` seeded with 42 draws an upper-triangular
  coupling matrix (`randn * 0.4`, mirrored to the full symmetric matrix) and a
  linear bias (`randn`). Its support has only `2**8 = 256` states, so
  `enumerate_exact()` evaluates every state in float64 and computes
  `p(s) = exp(-E(s)) / sum_s' exp(-E(s'))`.
* **Energy scale.** Both `quadratic_coef` and `linear_bias` are multiplied by
  an energy scale `s`. This multiplies every Hamiltonian value by `s`, so
  `s > 1` is colder than the target (`s = 1`). For this exponential family,
  `s` is an inverse-temperature factor.
* **SA samples.** For each seed, the script calls
  `BoltzmannMachine.sample()` 64 times with a new
  `SimulatedAnnealingOptimizer` per solve. The explicit schedule is
  `initial_temperature=2.0`, `alpha=0.95`, `cutoff_temperature=0.001`,
  `iterations_per_t=10`, and `size_limit=16`. Each returned row is treated as
  one sample; duplicates are retained (they are real probability mass). The
  optimizer can occasionally return fewer rows than `size_limit`; the actual
  per-seed count is stored as `n`. Every decoded row must contain exactly
  eight binary values, verified before conversion to integer counts.
* **Calibration and validation.** The energy-scale grid is
  `0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0`. Calibration uses solver seeds
  `1000, 2000, 3000`; the scale with the lowest mean total-variation distance
  on those seeds is selected. Held-out validation uses solver seeds
  `7000, 8000, 9000`, which never enter selection. Baseline `s = 1` and the
  selected scale are both re-evaluated on the same validation seeds. The
  script rejects overlapping solve-seed intervals, including identical
  starting seeds across the two splits.
* **Gibbs reference.** KPP's `BoltzmannMachine.gibbs_sample()` is run at the
  target scale with `num_steps=200` and `num_sample=4096` for each validation
  seed. It is a built-in, CPU-only reference path that needs no external
  solver. The CPU RNG state is restored after each run, with accelerator RNG
  states preserved. Its chains are finite and initialized randomly, so the
  comparison is empirical.

## Metrics

Let `p` be the exact target law and `q` the empirical frequency over all
returned rows (including duplicates).

| Metric | Definition | Target |
|---|---|---|
| `coverage` | Exact probability mass of states seen at least once: `sum_{q(s)>0} p(s)` | 1 |
| `tv` | Total-variation distance `0.5 * sum_s \|p(s) - q(s)\|` | 0 |
| `kl_p_q_smoothed` | `KL(p || q)` after adding `0.5` to every state count; reported explicitly because raw `q` is zero on unseen states | 0 |
| `energy_bias` | `\|E_q[E] - E_p[E]\|`; the signed `mean_energy` is also stored | 0 |
| `beta_eff` | Inverse temperature whose exact mean energy matches `E_q[E]` | 1 |

`coverage` rewards finding every state with non-negligible mass but says
nothing about how often it was returned; read it together with `tv`,
`energy_bias`, and `beta_eff`. `beta_eff` is an energy-moment diagnostic, not
a full distribution fit. In particular, `beta_eff > 1` indicates an
over-concentrated (colder) pool. The main selection criterion is `tv`, which
does not depend on the additive KL floor.

## Reference run

These are measured values from the default CLI arguments on the fixed CPU
model. Values are mean ± population standard deviation over the three seeds of
each split. The JSON was identical when run against the checked-out main
source (`fa4bcc4`) and the installed KPP 0.4.0 release.

| Exact 256-state law | Mean energy | Entropy | Top-16 mass |
|---|---:|---:|---:|
| | -0.6403 | 4.9260 | 0.3356 |

Calibration (solver seeds 1000, 2000, 3000):

| Energy scale | Coverage | TV | Energy bias | beta_eff |
|---:|---:|---:|---:|---:|
| 0.25 | 0.3553 ± 0.0056 | 0.6595 ± 0.0000 | 1.0267 ± 0.0057 | 2.448 ± 0.015 |
| 0.50 | 0.3703 ± 0.0090 | 0.6533 ± 0.0012 | 1.0134 ± 0.0017 | 2.414 ± 0.004 |
| 0.75 | 0.3874 ± 0.0128 | 0.6421 ± 0.0039 | 1.0052 ± 0.0024 | 2.394 ± 0.006 |
| 1.00 | 0.3977 ± 0.0059 | 0.6336 ± 0.0032 | 0.9962 ± 0.0018 | 2.372 ± 0.004 |
| 1.50 | 0.4270 ± 0.0043 | 0.6140 ± 0.0047 | 0.9837 ± 0.0019 | 2.342 ± 0.005 |
| 2.00 | 0.4857 ± 0.0044 | 0.5718 ± 0.0026 | 0.9577 ± 0.0018 | 2.282 ± 0.004 |
| 3.00 | 0.6354 ± 0.0153 | 0.4786 ± 0.0104 | 0.8791 ± 0.0101 | 2.118 ± 0.020 |

Held-out validation (solver seeds 7000, 8000, 9000):

| Sampler | Samples per seed | Coverage | TV | Energy bias | beta_eff |
|---|---:|---:|---:|---:|---:|
| Unscaled SA (`s = 1`) | 1024 | 0.3916 ± 0.0084 | 0.6336 ± 0.0028 | 0.9963 ± 0.0007 | 2.372 ± 0.002 |
| Scaled SA (`s = 3.00`, selected) | 1018 ± 2 | 0.6467 ± 0.0125 | 0.4698 ± 0.0038 | 0.8705 ± 0.0022 | 2.101 ± 0.004 |
| KPP `gibbs_sample` (200 steps) | 4096 | 0.9952 ± 0.0005 | 0.0871 ± 0.0021 | 0.0072 ± 0.0090 | 1.0057 ± 0.0090 |

At the chosen scale, SA sometimes returns fewer than the requested 16 rows per
solve; every returned row is retained and the actual count is recorded.
Increasing the energy scale from 1 to 3 improves all reported metrics on these
seeds, but the selected value is at the edge of the tested grid and the scaled
SA pool is still much colder than the target (`beta_eff ≈ 2.1`). Passing a 60%
coverage threshold alone would therefore not mean that the sampler matches the
Boltzmann distribution. The built-in Gibbs reference is much closer on this
tiny model; it is not evidence that this remains true for larger models or
that the same SA schedule is optimal elsewhere.

Empirical TV and coverage depend on sample count. Using the same 200 Gibbs
sweeps and validation seeds, a matched budget of 1,024 rows (the unscaled SA
budget) gives a mean TV of 0.1707. Independent draws from the exact law with
the same sample count and NumPy seeds give 0.1719. At 4,096 rows these values
are 0.0871 and 0.0866, respectively. The exact-law reference can be reproduced
by indexing the enumerated `states` with
`np.random.default_rng(seed).choice(len(states), size=n, p=probabilities)`.
This comparison shows the typical finite-sample TV fluctuation on the fixed toy model.

## Files

* `run_sampling_diagnostics.py` - model construction, exact reference,
  metrics, SA calibration, held-out validation, and the Gibbs reference.
* Repository-root `tests/test_bm_sampling_diagnostics.py` - unit checks for the
  Hamiltonian convention, energy scaling, metric edge cases, gauge-spin
  decoding, seed separation, and Gibbs reproducibility.

The tests use a scripted sampler instead of a live SA solver, so they do not
consume solver quota. Run only the new test module from the repository root
with `python -m pytest tests/test_bm_sampling_diagnostics.py -q`.
