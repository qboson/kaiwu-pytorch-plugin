# SA budget contract examples

These JSON files are complete examples for `--sa-budget-config`. They define
budget and contract identity only; they contain no data, model weights, SDK
credentials or historical ledger contents.

- `single_gpu_full_training.json`: single-GPU full 950-update training (30400 calls).
- `single_gpu_validation_658.json`: single-GPU full Validation-658 prediction (42112 calls).
- `single_gpu_historical_test_660.json`: single-GPU full Historical-Test-660 prediction (42240 calls).
- `six_gpu_full_reproduction.json`: six-GPU full training and prediction (690048 hard cap).

Example (plan-only commands do not need any of these flags):

```bash
gpu-forecast full-train --strategy sa --sa-provider real_sdk --allow-real-sdk \
  --gpu A100-P00 --seed 42 --out results/generated/full_training \
  --sa-ledger /path/to/ledger --sa-budget-config /path/to/single_gpu_full_training.json \
  --confirm-token EXECUTE_FULL_950_UPDATES --i-understand-full-cost --execute
```

Requirements:

- `--sa-budget-config` must be used together with `--sa-ledger`.
- All ledgers under the same `contract.registry_path` share the contract budget; creating a new ledger cannot bypass the total cap.
- Budget configuration has a SHA256 identity; an existing ledger rejects silent budget changes.
- Without a budget config, the conservative default budget is used.
- Example `registry_path` values are relative to the config file; copy configs to a writable workspace.
