# Reference MNIST results / MNIST 参考结果

This directory records the convolutional Equilibrium Propagation (EP) reference
runs in `ep-conv-sa/summary.json` (used to generate `training_curves.png` and
`training_curves.csv`), along with earlier archived 3-epoch `EPLinear` runs
(`ep-full-cpu`, `ep-full-cuda`, `bp-full-cpu`).

## Convolutional EP with Kaiwu SA

All convolutional SA runs below use `EPConv2d` (kernel 7, stride 3) +
`EPLinear`, squared one-hot output penalty (`output_penalty=1.0`), digit
center-cropping + standardization (`--crop --normalize`), `Adam`, `beta=2.0`,
and are evaluated on the official 10,000 MNIST test images:

| Model / Source | Spins | Setup | Test accuracy |
| --- | ---: | --- | ---: |
| `EPConv2d` (12 ch, 768-10, Kaiwu SA) | 778 | 20k train, `lr=0.0008`, `sa-alpha=0.92`, `sa-iter=30`, 6 epochs | **90.37%** |
| `EPConv2d` (8 ch, 512-10, Kaiwu SA) | 522 | 60k train, `lr=0.0005`, `sa-iter=25`, 15 epochs | **90.30%** |
| `EPConv2d` (8 ch, 512-10, Kaiwu SA) | 522 | 20k train, `lr=0.001`, `sa-iter=20`, 20 epochs | **90.21%** |

[EPIC-CIM](https://arxiv.org/html/2607.16271v1) reports **92.32% ± 0.37%**
test accuracy with all 60,000 MNIST training images (Table 1 and Section 3.2).
The separate 14-bit hardware experiment used 1,000 training images and 100
test images and achieved **91%** (Section 3.3). The SA runs above use the
official 10,000-image test set, so the hardware result is not directly comparable.

## Non-solver GPU acceleration (`K=1`, RTX 3060)

With batched Ising local-field construction, `int8` candidate transfer, and
on-device gauge decoding / layerwise scoring (`batch_size=64`, single candidate
`K=1`, 2048 samples, excluding solver time):

- `Conv 12ch (768-10)` (778 spins): CUDA is **1.20x** faster than single-thread CPU (`108.5 ms`).
- 3-layer networks under 3000 spins (`Conv16-512-10`, `Linear 784-512-256-10`): CUDA is **1.35x–1.97x** faster.

## Regenerating the reference figure

```sh
python example/ep_mnist/plot_reference_results.py --output-dir docs/_static/ep-mnist
```

本目录在 `ep-conv-sa/summary.json` 中记录了卷积 EP（Kaiwu SA）在官方 10,000 MNIST 测试集上的逐轮参考结果（用于生成 `training_curves.png` 与 `training_curves.csv`），同时保留了早期全连接 `EPLinear` 的归档结果。
