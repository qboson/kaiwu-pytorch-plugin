# Architecture and mathematical conventions

The package implements Boltzmann machine-based probabilistic time-series
forecasting.  The delivered application case is four-hour-horizon GPU demand
forecasting with conditional CRBM models, discrete residual encoding, exact
finite-state diagnostics and marginal quantile calibration.  The mathematical
core uses NumPy float64; optional Residual LSTM and gradient-diagnostic paths
require PyTorch.

## 1. End-to-end data flow

1. Hourly business demand and condition features form an origin bundle
   (`origins`, `conditions`, `anchors`, `targets`).
2. Each target is represented as a residual from the origin anchor and encoded
   by the frozen DDA-H codec as four 7-bit reflected Gray code words (28 visible
   binary units).
3. A conditional CRBM defines a joint energy over 28 visible units and 8
   hidden units conditioned on the origin vector `c`.
4. Negative-phase sampling uses Gibbs CD-k (training/inference), exact hidden
   enumeration (256 states, scientific diagnostic) or an external Ising
   simulated-annealing solver (training/inference where licensed).
5. Samples decode deterministically to physical demand
   `max(0, anchor + centre)`.  A marginal QAC map can be fitted on Fit PITs and
   applied to existing physical atoms without adding support.
6. Metrics evaluate marginal distribution, point forecast, 80% interval, upper
   tail, joint trajectory scores and paired block-bootstrap statistics.

## 2. Conditional CRBM

For visible binary vector `v` in `{0,1}^28`, hidden binary vector `h` in
`{0,1}^8` and condition vector `c` of length `Dc` (443 for W24 GPUs, 227 for
W12 GPUs):

```
E(v, h | c) = -A(c)^T v - B(c)^T h - v^T W h
A(c) = a + U c,   B(c) = b + V c
p(h_j = 1 | v, c) = sigmoid(B(c)_j + (W^T v)_j)
p(v_i = 1 | h, c) = sigmoid(A(c)_i + (W h)_i)
```

Free energy:

```
F(v, c) = -A(c)^T v - sum_j softplus(B(c)_j + (W^T v)_j)
log p(v | c) = -F(v, c) - log Z(c)
```

`CRBM.exact_marginal_gray` enumerates all 256 hidden states to obtain exact
marginal probabilities; `exact_joint_gray` keeps the shared hidden state so
`p(v_1..v_4 | c) = sum_z p(z|c) prod_h p(v_h|z,c)`.  These exact routines are
diagnostic references, not substitutes for real Gibbs/SA sampling.

## 3. DDA-H and Gray encoding

`encoding.py` constructs a 4 x 128 monotone integer centre table per GPU from
Train residuals: fixed central states `-16..16` plus greedy tail states with
lexicographic tie-breaking and endpoint support.  State index 64 is the zero
residual.  Physical indices map to reflected Gray code words via
`g = k ^ (k >> 1)`; each 7-bit word is expanded little-endian into visible
units.  Physical demand is `max(0, anchor + centre)`.

The codec NPZ stores `centres` (`[4,128]`), edges, support, zero-state indices
and training metadata.  The JSON view is a convenience derivative only.  GPU1
frozen `train_bits` contains binary physical codes; training uses `train_codes`
remapped through `codes_to_gray_bits`.  The other GPUs store Gray training bits
directly.

## 4. Sampling backends

- **Gibbs**: CD-k alternates conditional hidden and visible Bernoulli draws.
  Frozen inference uses 32 chains x 64 retained samples after 200 burn-in and
  thinning 10 (2048 samples per origin; duplicates retained).
- **Exact**: enumerates 256 hidden states.  Exact-IID joint draws sample a
  hidden state from `p(z|c)` and then all four visible words conditionally;
  the frozen RNG order is preserved for regression tests.
- **SA**: maps the 28 visible + 8 hidden spins plus one fixed `+1` auxiliary
  spin to a 37-spin Ising matrix (`s = 2x - 1`, energy identity
  `H = E + C`).  The Kaiwu SDK is optional and not distributed.  Inference uses
  64 calls x 32 samples; training uses one call x 32 samples per condition.
  Seed namespaces are derived from GPU, training seed, inference seed, origin
  or step and condition index, and must not be changed when reproducing frozen
  assets.
- **Visible-RB**: given visible samples `s` (`[B,S,Dv]`), the hidden layer is
  analytically averaged with
  `r = sigmoid(s W + B(c))`; `B(c)` is broadcast per condition `[B,1,Dh]`.
  Negative-phase sufficient statistics average over the sample axis first and
  then the batch.  For one visible sample per condition this reduces to the
  historical `stats1_from_visible` estimator.
- **Gradient diagnostics**: `gradient_diagnostics.py` compares 1-sample and
  32-sample Gibbs Visible-RB, sequential Gibbs, raw sampled-hidden estimator
  and stored 32-sample SA Visible-RB on identical snapshots without training or
  new SA calls.  These equal-sample diagnostics do not establish statistical
  equivalence, equal-compute advantage or full-retraining advantage.

## 5. QAC marginal calibration

QAC_V1 fits one monotone piecewise-linear CDF map per GPU/backend on Fit
origins 3091-3417 only (327 origins x 4 horizons = 1308 PIT intervals; minimum
1000).  Nodes are fixed at
`(0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1)`, endpoints are pinned,
shrinkage is fixed at 0.50 toward the identity map, and no node/shrinkage
search or per-horizon map is performed.  Mapping redistributes mass on existing
physical atoms only (support preserved, mass conservation tolerance `1e-12`).

Discrete randomized PIT uses strict `a < y` for `F(y-)` and `a <= y` for `F(y)`;
a 64-ULP coincidence guard recognizes mathematically coincident float64 atoms
produced by different anchor/arithmetic paths without turning true non-atom
positions into jumps.  Fit, embargo (3418-3421), Assessment (3422-3748) and
Historical Test (3753-4412) remain isolated.  QAC calibrates marginals only,
so QAC joint scores are not defined and QAC is never combined with the Copula.

## 6. Metrics, composite index and bootstrap

- CRPS is exact for discrete laws: `E|X-y| - 0.5 E|X-X'|`.
- Pinball loss at quantile level `tau`; 80% interval score uses central quantiles
  q10/q90 with `alpha = 0.2`; coverage is PICP80 and upper coverage is P(y<=q99).
- `J` is the equal mean over six GPUs of per-GPU model/Persistence CRPS ratios
  (never a ratio of six-GPU mean CRPS).  `ncrps`/`nrmse` are likewise equal
  means of per-GPU ratios.
- The four-dimensional descriptive composite index is
  `D_m = mean(CRPS ratio, point (MAE,RMSE) mean ratio, IS80 ratio, upper-tail
  P90/P95/P99 pinball mean ratio)` and `I = 100 / D_m`, with all six GPUs
  equally weighted at each dimension before averaging dimensions.  The P99-only
  sensitivity index is separately defined as `100 / mean_g(P99 ratio_g)`; it
  never reuses the P90/P95/P99 mean ratio.
- The paired circular block bootstrap uses block length 24, 2000 replicates and
  seed 20261207 with shared resampling indices across paired models.  Each
  replicate recomputes every GPU's dimension ratios, averages over GPUs first,
  then averages the four dimensions and takes `100 / D_m*`, matching the main
  evaluation order.  Direct-sample estimates, replicate means and 95% intervals
  are reported separately.
- Joint scores use two independent 1024-sample groups from the retained 2048
  scenarios: paired unbiased energy score (ES), variogram score (VS), pooled
  max/sum CRPS, interval/coverage indicators and any/all threshold Brier scores.
