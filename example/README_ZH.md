**语言版本**：[中文](README_ZH.md) | [English](README.md)

### 环境准备

在仓库根目录运行 `python -m pip install .`，即可安装与这份示例配套的 KPP。如果已安装兼容版本，按各示例的说明补装额外依赖即可。

### BoltzmannMachine 与 RestrictedBoltzmannMachine 的使用示例

* `run_bm.py`：演示如何使用 `BoltzmannMachine` 类进行模型实例化、采样、目标函数计算和参数优化。适用于理解玻尔兹曼机（Boltzmann Machine）的基本训练流程，包括采样和梯度反向传播。
* `run_rbm.py`：演示如何使用 `RestrictedBoltzmannMachine` 类进行训练，包括隐藏特征提取、采样、目标函数计算和参数优化。适用于理解受限玻尔兹曼机（Restricted Boltzmann Machine, RBM）的典型应用流程。

这两个脚本均完整展示了模型初始化、采样、目标函数计算、梯度下降和参数更新的全过程，可作为快速上手玻尔兹曼机相关模型的参考示例。

---

### Q-Diffusion

`example/qdiffusion/` 现在分为：
- `simple/`：最小化的训练与生成脚本
- `dplm/`：蛋白质案例工作流工具与适配代码

详细说明请参见 `example/qdiffusion/README_ZH.md`。

* `run_exact_likelihood.py`：通过 CPU 穷举双节点玻尔兹曼机的全部四种状态，验证 `BoltzmannMachine` 的精确似然梯度；这是对 `objective` 契约的数值检查，不是训练示例。

### 分类任务：手写数字识别

本节提供了两种互补的方法，分别基于不同的神经网络架构实现手写数字识别，均展示了无监督特征学习在分类任务中的作用。

#### 基于 RBM 的分类方法

该示例演示了如何在手写数字数据集（Digits）上使用受限玻尔兹曼机（RBM）进行特征学习与分类。适合初学者理解 RBM 在图像特征提取与分类中的应用流程，并可作为后续进阶实验与扩展的基础。主要内容包括：

* **数据增强与预处理**：先划分原始 8×8 手写数字图像，再仅将训练图像向上、下、左、右平移以扩充训练集。MinMaxScaler 仅拟合增强后的训练集，测试原图使用相同参数归一化；
* **RBM 模型训练**：实现 `RBMRunner` 类以封装 RBM 的训练过程，支持在训练过程中可视化生成样本和权重矩阵；
* **特征提取与分类**：训练完成后，利用 RBM 隐藏层的表示作为特征，输入逻辑回归模型进行分类；
* **可视化与分析**：支持在训练过程中生成样本并可视化权重，有助于观察和评估模型的学习效果。

请通过 `example/rbm_digits/rbm_digits.ipynb` 运行该示例。

详细说明请参见 `example/rbm_digits/README.md`。

#### 基于 DBN 的分类方法

该示例在 RBM 方法的基础上，进一步构建了一个完整的深度信念网络（Deep Belief Network, DBN），包含多层 RBM，提供更复杂的特征学习能力和灵活的训练策略。该实现可视作 RBM 方法的直接演进，展示了如何通过堆叠多个 RBM 来学习输入数据中越来越抽象的表示。主要内容包括：

* **层次化特征抽象**：每一层 RBM 学习对下一层激活模式的表示，形成“特征的特征”，从而捕捉数据中日益抽象的规律；
* **无监督预训练**：通过 `DBNPretrainer` 类实现逐层贪婪的 RBM 训练，使用对比散度（Contrastive Divergence）算法；
* **双重训练策略**：
  - *微调模式（Fine-tuning Mode）*：预训练后，使用 `SupervisedDBNClassification` 对整个网络进行端到端的反向传播微调；
  - *分类器模式（Classifier Mode）*：在 DBN 提取的特征上使用传统机器学习分类器；
* **高级架构设计**：基于 PyTorch 实现，并通过 `AbstractSupervisedDBN` 基类提供与 scikit-learn 的兼容性。

请通过 `example/dbn_digits/supervised_dbn_digits.ipynb` 运行该示例。

两个 Digits 示例均先用 `random_state=42` 留出 20% 原始图像，再增强训练集。内置数据集得到 7,185 个训练样本和 360 张测试原图，训练图像的平移版本不会进入测试集。

详细说明请参见 `example/dbn_digits/README.md`。

**依赖项**

```
scikit-learn
matplotlib
scipy
```

### 生成任务: 基于BM的数据生成
展示利用对比散度等方法对全连接的玻尔兹曼机进行无监督训练，从而生成与训练数据统计特性相似的新样本。该案例适合用于快速生成大量的小规模样本，且训练数据和模型规模较小的场景。

**模型构建**: 使用KL散度和NCL共同训练BM  
**训练流程**: 实现Trainer，实现学习率的scheduler和不同采样阶段的分别采样  
**数据可视化**：对采样结果的分布进行可视化  

通过`example/bm_generation/train_bm.ipynb`运行训练代码，通过`example/bm_generation/sample_bm.ipynb`运行测试代码
**依赖**
```
kaiwu
pandas
matplotlib
```

---

### 生成任务：基于Q-VAE的MNIST图像生成

该示例演示了如何在 MNIST 手写数字数据集上训练和评估量子变分自编码器（Quantum Variational Autoencoder, Q-VAE）模型。适用于希望了解 Q-VAE 模型训练、生成与评估流程的用户，并可作为生成模型进一步研究的基础。主要内容包括：

* **数据加载与预处理**：标准化加载 MNIST 数据集，结合展平（flatten）变换，并支持 GPU 加速；
* **模型构建**：搭建 Q-VAE 架构，包括编码器与解码器模块，以及基于 RBM 的潜在变量建模；
* **训练流程**：设计并实现完整的训练循环，跟踪损失函数、证据下界（ELBO）、KL 散度等指标，并支持检查点保存；
* **可视化与生成**：提供原始图像、重建图像与生成图像的并排可视化，直观评估模型性能。

请通过 `example/qvae_mnist/train_qvae.ipynb` 运行该示例。

安装步骤见 [MNIST 示例](qvae_mnist/README.md#dependencies)。

---

### 表征学习：基于QVAE的潜在特征提取与分类

该扩展示例展示了如何利用预训练的 Q-VAE 表示来完成下游分类任务，体现了 Bengio（2013）提出的“学习数据的表征，使得在构建分类器或其他预测器时更容易提取有用信息”的核心思想。主要内容包括：

* **无监督特征学习**：Q-VAE 编码器在无标签监督的情况下学习有意义的特征；
* **迁移学习**：预训练表征能够高效适配下游任务；
* **多任务能力**：同一套表征同时支持生成任务与分类任务；
* **模型可解释性**：通过 t-SNE 可视化对潜在空间结构进行定性评估，提供关于类别分离性和训练过程中聚类形成的深入洞察。

请通过 `example/qvae_mnist/train_qvae_classifier.ipynb` 运行该示例。

安装步骤见 [MNIST 示例](qvae_mnist/README.md#dependencies)。
---

### 表征学习：基于 QVAE 的单细胞数据

该示例演示了基于 QVAE 的单细胞表征学习。流程包括读取单细胞表达矩阵、训练 QVAE、提取低维表征、计算 UMAP、分析能量分布，并使用细胞类型标签评估聚类质量。支持多种下游评估（Leiden 聚类、分类、scIB、scGraph、DPT）。

通过 `example/qvae_cell/scripts/train.sh`（或带 CLI 参数的 `train_qvae_cell.py`）运行训练，通过 `example/qvae_cell/evaluate_benchmark.py --metrics clustering,classification,scib,scgraph` 运行评估。

详细说明请参见 `example/qvae_cell/README.md`。

**依赖项**
```
anndata
scanpy
leidenalg
scib_metrics
scgraph
### 时间序列预测：基于QDEQ的ETTh1预测

该示例在 ETTh1 数据集上训练一个参照 iTransformer 的小型预测模型，其编码器是一个 `QDEQ` 深度均衡层，不动点由 Kaiwu 模拟退火、CIM 或经典 Anderson 方法求解。主要内容包括：

* **深度均衡层**：权重共享的变量间注意力块通过 `QDEQ` 求不动点，反向使用隐函数定理；
* **Ising 求解器**：每一步更新的系数编码为 QUBO，交由传入的 Kaiwu 优化器求解；
* **求解器对比**：同一份权重可分别用 SA、CIM、Anderson 评估。

数据准备与运行命令见 `example/qdeq/README_ZH.md`，入口为 `example/qdeq/simple/simple_train_example.py`。

**依赖项**

```
pandas
```

### 均衡传播：MNIST 分类

`example/ep_mnist/` 在 MNIST 上训练 ±1 自旋的均衡传播网络（支持 `EPConv2d` 卷积和 `EPLinear` 全连接两种结构），由 Kaiwu 模拟退火求解 Ising 矩阵，支持平方 one-hot 输出惩罚（`--output-penalty`）、裁剪标准化（`--crop --normalize`）、Adam 优化器及整批 GPU 加速。快速验证可使用 `--limit-train 20 --limit-eval 20`，并用 `--output-dir` 指定独立输出目录。命令与参考结果（测试准确率 >90%）见 [example/ep_mnist/README_ZH.md](ep_mnist/README_ZH.md)。

**依赖项**

```
torchvision
```

---

### 组合优化任务：量子启发式金融投资组合优化

该示例演示如何基于 `kaiwu.torch_plugin._kaiwu_compat.qubo_matrix_to_ising_matrix` 与 `RestrictedBoltzmannMachine` 实现带基数约束的 Markowitz 均值-方差投资组合优化与 RBM 市场情景协方差增强，并在严格按时间顺序切分（零未来函数泄漏）的样本外窗口上进行定量评测。

* **零未来函数数据管线**：内置确定性多行业牛熊机制收益生成器（离线零下载一键可跑）与可选本地 CSV 收益/价格加载器，严格按时间划分训练期与样本外测试期。
* **精确 QUBO/Ising 映射与 RBM 情景增强**：将均值-方差与基数惩罚 $\lambda(\sum_i x_i - K)^2$ 转为等价 Ising 哈密顿量（误差 `< 1e-14`），统一支持 `local_sa`（离线免授权）、Kaiwu `sa` 与光量子 `cim` 后端，并结合 RBM 生成联合市场状态增强协方差估计。
* **精确最优性间隙评测**：统一对比 Equal-Weight (`1/N`)、Greedy Top-K Sharpe、Exact Brute-Force 精确最优解、QUBO-Ising 与 QUBO-Ising + RBM 的年化收益、波动率、夏普比率、最大回撤、基数可行性与最优性间隙。

运行方式：

```bash
python example/financial_portfolio/run_portfolio.py
```

详细说明请参见 [example/financial_portfolio/README_ZH.md](financial_portfolio/README_ZH.md)。

**依赖项**

```
仅依赖插件核心库（torch、numpy、kaiwu）
```
