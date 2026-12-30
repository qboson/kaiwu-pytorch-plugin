# 用受限玻尔兹曼机识别手写数字

[English](README.md)

本示例在 scikit-learn Digits 的 8×8 灰度图像上无监督训练受限玻尔兹曼机（RBM），再用逻辑回归将隐藏层特征分为 0–9 十类。基线模型直接使用 64 个像素训练逻辑回归，两种方法使用相同的测试集。

## 安装与运行

从仓库根目录运行：

```bash
python -m pip install . -r requirements/requirements_example.txt
cd example/rbm_digits
python -c "from rbm_classifier import train_classifier; train_classifier(n_iter=5, use_cim=False)"
```

也可以在该目录打开 [rbm_digits.ipynb](rbm_digits.ipynb)，依次运行单元格查看权重和混淆矩阵。`n_iter` 控制 RBM 的训练轮数。`use_cim=False` 使用模拟退火，设为 `True` 时需要 CIM 真机权限和配额。参见[项目中文说明](../../README_ZH.md)。

## 数据与评估

[RBMRunner](rbm_digits.py) 先以随机种子 42 将原图按 80% / 20% 划分为训练集和测试集，再将每张训练图像向上、下、左、右各平移一格，加上原图共得到五个样本。测试集保留原图。归一化器仅用增强后的训练集拟合，再应用于两个集合。

[分类脚本](rbm_classifier.py) 输出两种模型的测试准确率，以及各数字类别的精确率、召回率和 F1。混淆矩阵显示哪些数字容易被误判为其他数字。绘图时设置 `save_pdf=True` 可将图保存到 `results/`。

`RBMRunner.fit` 和 `transform` 支持 `X[::-1]`、`X[:, ::-1]` 等反向 NumPy 切片。转换为张量前会复制负步长视图，保留传入的样本和特征顺序。

## 依赖与主要参数

已有兼容版本的 KPP 时，可在安装示例依赖时固定当前 PyTorch 版本，例如 `python -m pip install -r requirements/requirements_example.txt "torch==2.7.0"`。使用定制 CPU 或 CUDA 构建时，先从相同的 PyTorch 软件源安装匹配的 TorchVision，例如 PyTorch 2.6.0 对应 TorchVision 0.21.0。

| 参数 | 用途 | RBMRunner 默认值 |
| --- | --- | --- |
| `n_components` | 隐藏单元数 | 256（分类示例为 128） |
| `learning_rate` | SGD 学习率 | 0.1 |
| `batch_size` | 每批训练样本数 | 100（分类示例为 32） |
| `n_iter` | RBM 训练轮数 | 30（Notebook 为 5 或 6） |
| `use_cim` | 启用 CIM 采样和精度转换 | `False` |
| `plot_img` | 训练时展示样本与权重 | `False` |
| `random_state` | 随机种子 | `None` |

分类器使用 `LogisticRegression(C=500.0, max_iter=1000)`。模拟退火采样器使用 `alpha=0.999` 和 `size_limit=100`。权重、重建图像和混淆矩阵的默认输出文件分别为 `qbm_weights.pdf`、`qbm_reconstructed_images.pdf` 和 `rbm_confusion_matrix_<suffix>.pdf`。
