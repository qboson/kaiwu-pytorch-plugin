**Language Versions**: [中文](README_ZH.md) | [English](README.md)

# QSparseCoding Example (8x8 Digits Dictionary Learning)

This example trains a `QSparseCoding` layer on scikit-learn's bundled 8x8
handwritten digits dataset (`load_digits`) and compares joint Ising sparse
coding against an independent matched-filter thresholding baseline using the
same learned dictionary.

## Dependencies

Requires `kaiwu-torch-plugin` and `scikit-learn` (no external dataset download
is needed).

## Quick Start

Run completely offline on CPU with the deterministic local-search Ising solver:

```bash
python example/qsparse_coding/digits_sparse_coding.py
```

Run with Kaiwu's `SimulatedAnnealingOptimizer` (requires an activated Kaiwu SDK
license via `python example/license_activate.py` or `USER_ID`/`SDK_CODE`):

```bash
python example/qsparse_coding/digits_sparse_coding.py --solver sa
```

## Key Options

- `--solver {local,sa}`: Ising solver backend (`local` by default).
- `--mode {binary,spin}`: Code alphabet (`{0, 1}` or `{-1, +1}`).
- `--num-atoms`: Number of dictionary atoms `K` (default: `16`).
- `--sparsity-weight`: Linear sparsity penalty `lambda` (default: `0.15`).
- `--epochs`, `--batch-size`, `--limit-train`, `--limit-test`: Training budget.

## Sample Output

With default options (`python example/qsparse_coding/digits_sparse_coding.py`,
`--solver local --mode binary --seed 42`), using the exact single-atom binary
independent threshold `lambda + 0.5 * ||w_k||_2^2` as the baseline:

```text
Test Ising Sparse Coding     -> MSE: 0.04550 | Energy: 1.7043
Test Independent Thresholding -> MSE: 0.04929 | Energy: 1.7931
```
