# SPQC + coupled-MCMC hybrid sampling experiments (课题 77)

This directory contains the reproducible study for the open project
**「大比特 SPQC 混合采样方法研究」**: a *fast global proposal* (SPQC /
LSB / supplied solver) followed by a *coupled-Markov-chain unbiased
correction* (meeting-time correction, a.k.a. UCD-style unbiased MCMC).

## Files

| file | purpose |
| --- | --- |
| `common.py` | small exact models, sparse bipartite Ising glasses, exact enumeration / TV helpers |
| `run_experiments.py` | CPU experiment suite: `--parts small rbm scaling hardware` |
| `run_hardware.py` | submits integer Ising matrices to the real Kaiwu SPQC through `CIMOptimizer` and stores the returned configurations verbatim |
| `make_figures.py` | regenerates `results/figures/*.png` from the JSON results |
| `results/small_exact.json` | exact-enumeration checks (Gibbs finite-sweep bias, UCD unbiasedness, meeting times) |
| `results/rbm_ptt.json` | PTT vs Gibbs on a symmetric bimodal RBM (exact mode occupancy) |
| `results/scaling.json` | sparse bipartite glasses `N = 64 ... 10000`, weak and strong coupling |
| `results/hardware/hw_*.json` | raw SPQC records: precision-adjusted Ising matrix, 10 configurations, elapsed seconds |
| `results/hardware_analysis.json` | energies, CEM effective temperatures, LSB calibration, UCD cold vs warm-start statistics |
| `REPORT.md` | full Chinese experimental report (method, results, discussion, limitations) |

## Library code added to the plugin

* `src/kaiwu/torch_plugin/bm/hybrid_sampling.py`
  * `DenseBitGibbsKernel`, `RBMBitGibbsKernel`, `SparseBipartiteGibbsKernel`
  * `as_gibbs_kernel`, `gibbs_sample`
  * `coupled_unbiased_estimate` (time-shifted faithful-coupling estimator)
  * `proposal_states_from_solver`, `ParallelTempering`
* `src/kaiwu/torch_plugin/bm/sampling_baselines.py`
  * `LangevinSimulatedBifurcation` (LSB sampler, dense and sparse bipartite)
  * `TrajectoryTempering` (PTT ladder with Metropolis swaps)
  * `estimate_effective_temperature` (CEM conditional-MLE inverse temperature)
* `tests/test_hybrid_sampling.py`, `tests/test_sampling_baselines.py`

## Reproducing

Environment used for the run (CPU only):

```bash
python -m venv D:/kpp77_env
D:/kpp77_env/Scripts/python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
D:/kpp77_env/Scripts/python.exe -m pip install numpy scipy matplotlib pytest
```

Run from `experiments/spqc_hybrid_sampling` with `src` on `PYTHONPATH`:

```bash
export PYTHONPATH="<repo>/src"
python run_experiments.py --parts small rbm scaling     # CPU, a few minutes
python make_figures.py

# real SPQC (needs the Kaiwu SDK license, see repo README):
python run_hardware.py --names hw_n20_glass hw_n32_glass hw_n64_glass \
    hw_n100_glass hw_n100_glass_b hw_n100_glass_c
python run_experiments.py --parts hardware
```

Unit tests:

```bash
python -m pytest tests/test_hybrid_sampling.py tests/test_sampling_baselines.py -q
```

## Hardware protocol and caveats

* The SPQC was called in `optimization` mode (`task_mode="optimization"`),
  which returns 10 spin configurations per task; the `sampling` mode with
  `sample_number` was not used for these runs.  The returned 10 states are
  treated as an empirical **proposal distribution** `mu` — not as calibrated
  Boltzmann samples — which is exactly the setting the UCD correction is
  designed for.
* Each submitted matrix is the 8-bit precision-adjusted integer Ising matrix
  `M_adj = kaiwu.adjust_ising_matrix_precision(M, 8)`, stored in the raw JSON
  together with the solutions.  `kernel_from_adjusted_ising` maps the Kaiwu
  convention `H(s) = -0.5 [s,1]^T M [s,1]` to the bit energy
  `E(x) = -b^T x - 0.5 x^T W x`; the affine equivalence was verified on every
  hardware sample (`energy_affine_check_std == 0.0`).
* Seed and instance definitions are in `run_hardware.py` (`specs`).
