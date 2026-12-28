**语言版本**：[中文](README_ZH.md) | [English](README.md)

# QSparseCoding 示例（8×8 手写数字字典学习）

本示例在 scikit-learn 内置的 8×8 手写数字数据集（`load_digits`）上训练
`QSparseCoding` 稀疏编码层，并在同一组学到的字典上对比联合 Ising 稀疏编码与
独立阈值编码基线的测试集重建误差与能量。

## 依赖项

仅需 `kaiwu-torch-plugin` 与 `scikit-learn`，无需下载外部数据集。

## 快速运行

使用内置的确定性局部搜索 Ising 求解器，在 CPU 上完全离线运行：

```bash
python example/qsparse_coding/digits_sparse_coding.py
```

使用 Kaiwu SDK 的 `SimulatedAnnealingOptimizer` 运行（需先通过
`python example/license_activate.py` 或 `USER_ID`/`SDK_CODE` 激活许可证）：

```bash
python example/qsparse_coding/digits_sparse_coding.py --solver sa
```

## 常用参数

- `--solver {local,sa}`：Ising 求解器后端（默认 `local`）。
- `--mode {binary,spin}`：离散编码字母表（`{0, 1}` 或 `{-1, +1}`）。
- `--num-atoms`：字典原子数量 `K`（默认 `16`）。
- `--sparsity-weight`：线性稀疏惩罚系数 `lambda`（默认 `0.15`）。
- `--epochs`、`--batch-size`、`--limit-train`、`--limit-test`：训练规模与轮数控制。

## 参考输出

使用默认参数运行（`python example/qsparse_coding/digits_sparse_coding.py`，
`--solver local --mode binary --seed 42`），对比采用数学等价单原子阈值
`lambda + 0.5 * ||w_k||_2^2` 的独立阈值基线：

```text
Test Ising Sparse Coding     -> MSE: 0.04550 | Energy: 1.7043
Test Independent Thresholding -> MSE: 0.04929 | Energy: 1.7931
```
