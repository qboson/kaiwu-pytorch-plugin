# Examples

These examples do not call the Kaiwu SDK, train formal models or write frozen
results.

- `python examples/offline_quickstart.py`: synthetic DDA-H codec, small CRBM,
  exact marginal, Exact reference prediction/CRPS and 37-spin Ising energy
  identity.  Output is an engineering self-check, not a scientific result.
- `python examples/frozen_recheck.py`: recompute TABLE-01/02 from the delivered
  per-origin NPZ and compare with frozen CSVs; requires `results/frozen/`.
- `python examples/frozen_data_entry.py`: demonstrate the frozen data entry
  with synthetic inputs by default; raw/anchor semantics are documented in
  `data/README.md`.
