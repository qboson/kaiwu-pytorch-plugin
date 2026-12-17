# 基于玻尔兹曼机的RNA序列生成

## 目的

在一个小样本任务上训练BM进行数据增强，预期看到生成效果相较于增强前有所提升。

本示例用于完整展示 BM 在小样本 RNA 序列数据上的训练、生成与评估流程，体现量子增强的BM能更高效地探索高维序列空间，在小样本条件下生成多样性更高的候选序列。


Aptaswitch为一类能通过高亲和力和特异性结合特定目标分子（如蛋白质、小分子、离子等）的短核酸序列。当Aptaswitch与目标分子结合时，会发生构象变化（如折叠或解折叠），从而发出荧光。

因此，遇到目标分子时，发生构象变化的Aptaswitch的比例越高意味着该Aptaswitch有更好的性能。原论文收集384条长度为137的Aptaswitch序列训练判别器，将其他任务的生成器迁移至该领域，并优化z使得生成序列的预测值提升。

性能指标：遇到目标分子时发生构象变化的 Aptaswitch 比例越高，性能越好。

模型流程如下图所示：

<img width="641" height="360" alt="1" src="https://github.com/user-attachments/assets/f4c1026e-7e85-448d-8af8-8747b38229b4" />

上图为原模型流程，从正态分布采样出100个128维的z，经过生成器生成Aptaswitch，进入判别器进行预测，通过预测值对z不同维度的梯度优化z。
### 本实验方法

采用上述原始流程（由代码实现），但使用BM学习z，并生成性质更好的z，在小样本条件下进行数据增强，对比增强前后的判别器效果。

### 结果展示

原论文结果如下图：

![](../../imgs/mRNA_example/orgresult.png)

本案例使用优化后的100个z训练BM（将浮点数二值化为0/1），采样生成新的z，使用同样的判别器得到预测值，并使用高预测值的表示迭代训练，预期预测值有所提升，结果如下图所示：
![](../../imgs/mRNA_example/newresult.png)

## License 激活

运行脚本与 notebook 会自动进行 Kaiwu SDK 授权门控：有效缓存 license
会被复用并输出 `[license] OK (cached)`；无缓存时，notebook 会在当前
cell 内提示输入凭证对，脚本在终端提示输入，完成后输出
`[license] OK (activated)`。非交互环境（CI、管道 stdin）会直接给出
激活指引而非 SDK 原始报错。也可以从仓库根目录一次性手动激活：

```bash
python example/license_activate.py
```

或在运行前导出 `USER_ID` / `SDK_CODE`（见
`docs/source/getting_started/installation.md` 的 "Kaiwu SDK
Configuration & License" 一节）。

