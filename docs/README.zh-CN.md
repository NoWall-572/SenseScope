[![SenseScope](../assets/sensescope.svg)](../README.md)

# 🏠 谁能知道你在哪里？

[English](../README.md) · [🤗 Hugging Face 数据集](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM) · [🗄️ Zenodo 归档](#zenodo) · [📡 BFI 采集教程](https://github.com/NoWall-572/BFI-Acquisition-Tutorial)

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
| 📦 下载全部记录、划分和权重，约 884 MB | `python tools/fetch_data.py --subset all` |
| 🗺️ 下载全部文件后重新评估 25 格定位 | `python localization/evaluate_models.py --data-root data --cpu` |
| 🧪 复现两个频段的五种子 CNN 实验 | `python tools/repeat.py cnn` |
| 🎚️ 比较七种输出策略 | `python tools/repeat.py policies` |
| 🧩 只下载两份划分清单，约 21 KB | `python tools/fetch_data.py --subset splits` |
| 🛡️ 从原始结果重算论文表格 | `python tools/representation.py summary` |
| 🧬 评估 15 个已归档的全局定位模型 | `python tools/representation.py evaluate --cpu` |

[复现说明](REPRODUCTION.md)列出了数据划分、参数和复测差异。

## 🛡️ 设备识别率下降了多少？

定位模型完成设备校准后，我们冻结模型，在隐藏层的 256 维特征上分别训练四种设备分类器。下面是每个模型取最强探针、每个种子取三台目标设备的平均值，再对五个种子取平均的结果。

| 频段 | 普通微调后的设备平衡准确率 | 隐私微调后 | 降幅 | 定位宏准确率 |
|---|---:|---:|---:|---:|
| 40 MHz | 77.03% | **50.09%** | **26.94 个百分点** | 81.60% → 80.22% |
| 80 MHz | 77.37% | **65.27%** | **12.10 个百分点** | 81.10% → 79.88% |

🧮 `python tools/representation.py summary` 会读取[十份逐种子记录](../reference/representation/)，核对[论文表格](../reference/representation.csv)的 8 行均值和样本标准差。这个步骤只用 Python 标准库，无需下载 BFM。

🔬 安装依赖后，下面三条命令依次对应重新训练探针、用真实数据做单轮测试、按完整配置训练一个种子。

```bash
python tools/representation.py probe --band 40 --model global_adversarial --seeds 42 --cpu
python tools/representation.py smoke --band 40 --cpu
python tools/representation.py train --band 80 --seeds 42
```

第一条命令测试一个全局模型。上表的结果来自三台设备各自微调后的模型。Hugging Face 提供两个频段的全局基线权重，以及 40 MHz 的全局隐私权重，每组 5 个。运行 `python tools/representation.py train` 可训练两个频段的全部五个种子，包括 80 MHz 全局隐私模型和各设备的微调模型。新权重和指标保存在 `runs/representation/train/`。

📖 [完整实验指南](REPRESENTATION.md) · [训练与探针代码](../localization/privacy_objective.py) · [划分与权重清单](../assets/representation.json)

<a id="zenodo"></a>
## 🗄️ Zenodo 归档

请引用 [CHI 论文](../README.md#citation)，并按使用的实验材料引用下方对应版本的 DOI。离线复现时，请将数据归档的 18 个 ZIP 解压到同一目录，再按包内 README 操作。

| 实验材料 | 公开版本 | 版本 DOI | 归档许可 |
|:---|:---|:---|:---|
| 💻 代码与参考结果 | [GitHub · `246aeb333f96`](https://github.com/NoWall-572/SenseScope/tree/246aeb333f96d0104ea08985790d1118dd7aaaa1265aced2e41bb06d6022b501) | [10.5281/zenodo.25500294](https://doi.org/10.5281/zenodo.25500294) | [Apache-2.0](../LICENSE) |
| 📡 BFM 采集数据、划分清单与模型权重 | [Hugging Face · `12a69ab57ce2`](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM/tree/12a69ab57ce2fe0997ac6e53941acbc20155c7a9) | [10.5281/zenodo.25500296](https://doi.org/10.5281/zenodo.25500296) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

实验脚本仍会从 Hugging Face 按需下载文件，无需 Zenodo 账号。

## 📚 从采集到分析

想亲手采集 Wi-Fi 反馈，可以从我们的伴生项目 [**BFI Acquisition Tutorial**](https://github.com/NoWall-572/BFI-Acquisition-Tutorial) 开始。教程介绍商用设备上的反馈采集，SenseScope 从还原后的复数矩阵开始分析。[数据格式说明](DATA_FORMAT.md)列出了每个字段和模型输入。请在获得授权并征得相关人员同意的环境中采集。

📖 [引用论文](../README.md#citation) · ⚖️ [代码许可证](../LICENSE)
