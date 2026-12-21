# Environment and dependency notes

- Python: 3.10 or later; the recorded reference environment is Python 3.10.12
  on Linux x86_64.
- Core scientific stack: NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, PyYAML 5.4.1
  (see `requirements.lock`).  The optional client SDK runtime pins are in
  `requirements.client_sdk.lock`.
- Optional PyTorch: expected `>=2.0`; recorded reference `2.7.0+cpu`.  Needed
  for Residual LSTM, frozen PyTorch replay and equal-sample gradient diagnostics.
  Without PyTorch those features raise explicit errors or tests skip.
- Real SA: the Kaiwu SDK, license and credentials are not distributed.  Real
  execution requires separate authorization, a valid environment, a persistent
  budget ledger and a budget contract.  Default commands perform zero SDK calls.
- Native Windows is not supported for `status`/ledger file locking because
  `fcntl` is unavailable; use Linux or WSL2.
- Checkpoint/model files are loaded as trusted local assets.  Do not load
  untrusted `.pt`/`.npz` files; keep frozen assets read-only and verify SHA256
  identities against `results/manifest.json` and `assets/registry.json`.

Install verification:

```bash
python -m pip install .
python -m pip check
gpu-forecast status
```
