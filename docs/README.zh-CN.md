[![SenseScope](../assets/sensescope.svg)](../README.md)

# 🏠 谁能知道你在哪里？

[English](../README.md) · [🤗 Hugging Face 数据集](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM) · [📡 BFI 采集教程](https://github.com/NoWall-572/BFI-Acquisition-Tutorial)

一盏走廊灯只需要知道你是否进入照明区域。它有必要知道你站在哪一格，或者把消息发给主人吗？SenseScope 让共享空间里的住户和访客共同选择应用能获得什么结果、谁能接收、授权持续多久。

这是 ACM CHI ’27 论文 **Who Gets to Know Where? Making Commodity Wi-Fi Sensing Privacy-Preserving and Negotiable in Shared Spaces** 的技术实验仓库。

## 🚀 先点亮走廊灯

```bash
git clone https://github.com/NoWall-572/SenseScope.git
cd SenseScope
python tools/demo_capability.py
```

这个例子只依赖 Python 标准库。两次请求分别得到区域 0 和 1。撤销授权后，下一次请求返回 `revoked`。

## 🛰️ 用真实数据重放实验

推荐 Python 3.12。执行 `python -m venv .venv` 后，Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境，macOS 和 Linux 使用 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
python tools/replay.py
```

脚本自动从 Hugging Face 下载约 **28.62 MB**，包括 28 份独立测试记录和 8 个冻结定位模型。文件经 SHA-256 校验后保存在 `data/`。不需要 GPU、采集设备或账号。再次运行可用 `python tools/replay.py --offline`。

| 频段 | 独立测试帧 | 全局模型区域平衡准确率 | 设备校准后 |
|---|---:|---:|---:|
| 40 MHz | 2,157 | 57.94% | **60.44%** |
| 80 MHz | 3,195 | 65.04% | **66.78%** |

网关先在 25 个网格中预测一格。`row2-v1` 再把 1–10 号格映射到区域 0，把 11–25 号格映射到区域 1。应用只拿到区域判断及策略标识。完整混淆矩阵保存在 `runs/replay.json`。

## 🧭 按需下载与复现

| 目标 | 命令 |
|---|---|
| 🔎 查看 30 帧真实 BFM | `python tools/fetch_data.py --subset sample` |
| 📦 下载全部数据和定位权重，约 846 MB | `python tools/fetch_data.py --subset all` |
| 🗺️ 下载全部文件后重新评估 25 格定位 | `python localization/evaluate_models.py --data-root data --cpu` |
| 🧪 复现两个频段的五种子 CNN 实验 | `python tools/repeat.py cnn` |
| 🎚️ 比较七种输出策略 | `python tools/repeat.py policies` |
| 🛡️ 检查隐私训练目标的两阶段更新 | `python localization/privacy_objective.py` |

[复现说明](REPRODUCTION.md)列出了数据划分、参数和复测差异。[隐私表征实验](REPRESENTATION.md)提供了论文结果和按公式实现的训练目标。原始探针训练脚本、逐块划分清单和隐私模型权重未包含在这个版本中。仓库不含受试者记录。

## 📚 从采集到分析

想亲手采集 Wi-Fi 反馈，可以从我们的伴生项目 [**BFI Acquisition Tutorial**](https://github.com/NoWall-572/BFI-Acquisition-Tutorial) 开始。教程介绍商用设备上的反馈采集，SenseScope 从还原后的复数矩阵开始分析。[数据格式说明](DATA_FORMAT.md)列出了每个字段和模型输入。请在获得授权并征得相关人员同意的环境中采集。

📖 [引用论文](../README.md#citation) · ⚖️ [代码许可证](../LICENSE)
