# Windows 环境安装指南（kaiwu-pytorch-plugin）

> 本文记录在 Windows x64 + Python 3.14 环境下从零搭建、跑通 `example/rbm_digits` 的完整过程（2026-12 验证通过），整理了国内网络环境下的镜像选择、大依赖包下载、SDK License 配置等常见问题的解决方法，供 Windows 开发者参考。

## 参考环境（本文验证通过的版本组合）

| 组件 | 版本 |
|---|---|
| OS | Windows x64 |
| Python | 3.14.x（Miniconda base） |
| torch | 2.15.0 (cp314) |
| torchvision | 0.29.2 |
| kaiwu | 1.4.4 |
| kaiwu-torch-plugin | 0.4.0 |
| numpy | 2.5.5 |

> Python 3.9–3.13 用户按官方 README 常规流程安装即可，本文主要补充 3.14 及国内网络环境下的注意事项。

## 1. 前置准备

- Git（[git-scm.com](https://git-scm.com/download/win)，默认选项安装即可）
- Python 3.9+（推荐 3.10+；3.14 需较新版本 torch，见第 4 节）
- [开物平台](https://platform.qboson.com) 账号（用于获取 SDK 授权码，见第 5 节）

## 2. 克隆仓库

```bash
git clone https://github.com/qboson/kaiwu-pytorch-plugin.git
cd kaiwu-pytorch-plugin
```

## 3. 安装依赖

```bash
pip install . -r requirements/requirements_example.txt
```

**国内镜像建议**：网络较慢或超时时可加 `-i` 指定镜像：

```bash
pip install . -r requirements/requirements_example.txt -i https://mirrors.aliyun.com/pypi/simple/
```

> 实测提示：个别包在部分镜像源可能返回 403（如某次清华源下载 setuptools 报 403），换一个镜像源重试通常即可解决。

## 4. Python 3.14 用户的注意事项

1. **torch 版本**：3.14 需要 cp314 的 wheel，要求 torch ≥ 2.9（本文用 2.15.0）。若安装报"找不到匹配版本"，先升级 pip 再试。
2. **大包下载慢的替代方案**：torch 的 Windows wheel 约 120 MB，pip 单线程下载可能很慢。可以绕过 pip：
   - 从 [PyPI torch 页面](https://pypi.org/project/torch/#files)（或镜像站的对应页面）下载与你的 Python 版本匹配的 whl 文件；
   - ⚠️ 文件名认准 `cp314-cp314-win_amd64.whl`——**结尾多一个 `t` 的 `cp314t` 是 free-threaded 版本，不要装错**；
   - 然后本地安装：`pip install 下载路径\torch-2.15.0-cp314-cp314-win_amd64.whl`
   - 装好 torch 后重跑第 3 节的完整安装命令，pip 会跳过 torch 继续装其余依赖。
3. **小技巧**：把 whl 文件直接拖进 cmd 窗口会自动填入完整路径，避免手打路径出错。

## 5. SDK License 配置

首次运行示例调用优化器时，SDK 会依次提示：

```
Please enter user ID:
Please enter sdk code:
```

两个凭证的获取位置：登录 [开物平台](https://platform.qboson.com) → 个人中心 → **SDK 授权码** 面板（包含用户 ID、SDK 授权码、到期时间）。

**注意事项：**

1. **务必使用面板上的"复制"按钮**。用户 ID 是一长串数字，手敲极易出错——实测手敲时一位数字抄错即导致验证失败。
2. **报错辨析**：输入错误时 SDK 报 `SDK authorization code expired or incorrect`。注意这条报错**不一定是真过期**，先检查是否复制正确、是否与自己的账号配对，再检查到期时间。
3. SDK 授权码有**有效期**，到期后在同一面板点「重置」生成新码，重新运行示例填入即可。

## 6. 验证安装：运行 rbm_digits 示例

```bash
cd example/rbm_digits
python -c "from rbm_classifier import train_classifier; train_classifier()"
```

**预期输出**：训练过程中会打印迭代信息（CPU 约数分钟），并可能弹出可视化图片窗口（关闭窗口后程序继续）。结束时输出两组 `classification_report` 与 Test Accuracy：

```
Logistic regression using RBM features:
Test Accuracy: ≈0.91

Logistic regression using raw pixel features:
Test Accuracy: ≈0.90
```

使用 kaiwu 优化器采样训练的 RBM 特征，准确率应不低于直接使用原始像素。若能复现以上输出，说明环境搭建成功。

## 7. 常见问题（FAQ）

| 现象 | 原因与解决 |
|---|---|
| pip 下载速度极低（几十 KB/s） | pip 单线程下载对大包不友好。用第 4 节的"浏览器直下 whl + 本地安装"方法绕过 |
| 镜像源返回 403 | 换镜像源重试（阿里云 / 腾讯云 / 清华等），通常是单源限流 |
| 安装结束时出现红色 dependency conflict 提示 | 若提示涉及的是机器上已有的其他包（如 Anaconda 系工具）而非 torch/kaiwu 本身，不影响本插件使用，可忽略 |
| license 验证失败（expired or incorrect） | 按顺序排查：① user_id 是否抄错（用复制按钮）；② 授权码是否与账号配对；③ 到期时间是否已过（面板「重置」） |
| `python` 版本与预期不符 | Windows 上可能同时存在多个 Python（如 Miniconda 与独立安装版）。用 `python -c "import sys; print(sys.executable)"` 确认当前使用的是哪一个，确保 pip 装到了同一个解释器 |
