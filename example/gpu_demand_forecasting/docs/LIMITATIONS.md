# Validation scope and scientific limitations

## Current validation scope

- Software 1.2.3 integrates the accepted evaluation and calibration
  corrections into one standard source tree used for the customer software
  package and the KPP application candidate.
- Frozen-asset validation is deterministic re-aggregation/re-scoring of
  existing predictions and QAC PITs.  No new model training, full prediction
  or new real SA SDK call was performed for this release.
- Historical official full reproduction was completed in the earlier delivery
  process and remains a separate evidence record; it is not re-executed here.

## Scientific limitations

1. **No equal-sample full retraining.**  The equal-sample gradient diagnostic
   compares negative-phase estimators at identical snapshots; it does not
   establish statistical equivalence, equal-compute advantage or complete
   retraining advantage between Gibbs and SA.  The historical 81.85% gradient
   reduction is retained only as a configuration contrast (1-sample Gibbs vs
   32-sample SA+Visible-RB), not as an SA-algorithm causal claim.
2. **Historical Train anchor path.**  Train replay retains the frozen float32
   standardised last-frame inverse anchor to preserve frozen codec and
   checkpoint identity.  Validation/Fit/Assessment/Test use raw
   `Y[origin,gpu]`.  The remaining Train historical path is a boundary of the
   frozen replay, not an evaluation anchor rule.
3. **Exact diagnostics and native-atom boundaries.**  Validation-side exact
   diagnostic PMFs and Persistence residual-row native laws were deterministically
   re-decoded with raw anchors in this release, and joint validation scenarios
   were refreshed accordingly.  Continuous scores change by ~1e-6 or less, while
   discrete boundary indicators (PICP80/Coverage/Brier) can shift where an atom
   coincides with an observation.  Historical Test anchors were already raw.
   Residual LSTM/LightGBM validation grid/quantile assets had a stored anchor
   difference only at origin 3091; their scoring laws are precomputed PMF/
   quantile assets and are invariant to that stored field.
4. **Bootstrap and QAC statistical conditions.**  The block bootstrap reflects
   uncertainty over fixed frozen models, fixed sampling records and fixed QAC
   maps; it does not include model retraining, sampler initialisation or
   calibration-fit uncertainty.  QAC calibrates marginal distributions only;
   extreme-tail extrapolation still needs prospective validation.
5. **Gradient diagnostic sampling details.**  The Gibbs 32-sample diagnostic
   uses 32 independent data-initialised chains with five full-block sweeps; it
   does not reproduce the full training optimiser trajectory or per-condition
   equilibrium burn-in.  Effective sample size is near 32, but shared
   initialisation and finite mixing remain limitations.  Five CD sweeps and
   256-depth SA are not equal-compute budgets.
6. **Historical exposure remains.**  Validation-658 and Historical-Test-660 are
   historically exposed ranges; they are not new unseen generalisation
   evidence.  Validation is a development reference and Fit-inclusive
   Validation is not an out-of-sample QAC ranking set.
7. **Sampling fidelity and admission boundaries.**  Frozen sampling fidelity
   has open items (including GPU1 full Test fidelity), production admission is
   not granted, quantum advantage is not established, and customer final
   acceptance is a separate process.  Composite index and joint scores are
   descriptive, not admission verdicts.

These limitations are preserved alongside the corrected results; no unverified
performance or advantage claim is made by the software.
