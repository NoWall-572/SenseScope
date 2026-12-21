<div align="center">

<img src="assets/sensescope.svg" width="100%" alt="SenseScope — Wi-Fi feedback reaches a 25-cell locator and a hallway light receives one region bit.">

### Who Gets to Know Where? Making Commodity Wi-Fi Sensing<br>Privacy-Preserving and Negotiable in Shared Spaces

**Ruiyang Huang · Lin Zheng · Fengrui Liu · Qian Zhang · Ning Gao**

[![ACM CHI 2027](https://img.shields.io/badge/ACM_CHI_2027-Accepted-146c68?style=flat-square)](#citation)
[![Hugging Face dataset](https://img.shields.io/badge/🤗_Hugging_Face-544%2C957_frames-ffc857?style=flat-square)](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM)
[![Python](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-cc4d38?style=flat-square&logo=pytorch&logoColor=white)](localization/bfm_localization.py)
[![Code license](https://img.shields.io/badge/Code-Apache_2.0-5455a2?style=flat-square)](LICENSE)

[⚡ Quick start](#quickstart) · [🤗 Dataset](#dataset) · [🧪 Experiments](#experiments) · [📡 Capture tutorial](#tutorial) · [📖 Cite](#citation) · [🇨🇳 中文指南](docs/README.zh-CN.md)

</div>

**Would you let a hallway light know you walked in? Would you let it tell someone exactly where you stood?** 💡

SenseScope lets people sharing a space decide what a Wi-Fi sensing application can learn, who can receive the answer, and when access ends. In the lighting experiment, the gateway estimates a location among 25 cells. The plug-in gets a single region bit, together with the policy name and version. Withdraw permission and the next request is denied.

> [!TIP]
> **Try the paper's lighting experiment on your laptop.** One command downloads 28.62 MB from Hugging Face and replays 5,352 real frames on the CPU. No radio hardware, GPU or account required.

<a id="quickstart"></a>
## ⚡ From a clean clone to a working light

```bash
git clone https://github.com/NoWall-572/SenseScope.git
cd SenseScope
python tools/demo_capability.py
```

The demo uses only the Python standard library. Two illustrative predictions land in different regions. The third request comes after withdrawal.

```text
Released: {"policy_version": "row2-v1", "profile": "hard_geofence", "region": 0}
Released: {"policy_version": "row2-v1", "profile": "hard_geofence", "region": 1}
After withdrawal: revoked
```

### 🛰️ Replay the real recordings

Use Python **3.12** in a fresh virtual environment. Run `python -m venv .venv`, then activate it with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python tools/replay.py
```

The script checks each file against the [SHA-256 manifest](assets/manifest.json), runs the frozen locators, sends each prediction through the [capability service](experiments/capability_policy.py) and writes `runs/replay.json`. Use `python tools/replay.py --offline` for a repeat run with cached files.

| 📶 Independent captures | Files | Frames | Cells seen | Global locator | Device-calibrated locator |
|:---|---:|---:|---:|---:|---:|
| 40 MHz | 12 | 2,157 | 9 | 57.94% | **60.44%** |
| 80 MHz | 16 | 3,195 | 13 | 65.04% | **66.78%** |

These are **region balanced accuracies**. Each region contributes equally, even when one has more frames. The `row2-v1` policy maps cells 1–10 to 0 and 11–25 to 1. A wrong cell can still yield the right lighting decision. [See the confusion matrices →](reference/replay.json)

<a id="dataset"></a>
## 🤗 The data live on Hugging Face

[**SenseScope-BFM**](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM) contains **178 recordings** and **8 frozen locators**. This repository holds the code and a small file index. Pick the smallest download that fits your experiment.

| 🎒 What you want | Command | Payload |
|:---|:---|---:|
| 🔎 Inspect 30 real frames | `python tools/fetch_data.py --subset sample` | 21.8 KB |
| 💡 Replay only | `python tools/fetch_data.py --subset replay` | 28.62 MB |
| 📻 Train at 40 MHz | `python tools/fetch_data.py --subset captures --band 40` | 348.13 MB |
| 📶 Train at 80 MHz | `python tools/fetch_data.py --subset captures --band 80` | 478.29 MB |
| 🗃️ All captures and checkpoints | `python tools/fetch_data.py --subset all` | 846.43 MB |

The first run fetches a pinned revision. Later runs reuse verified files in `data/`. Each NPZ preserves complex64 matrices with **122 × 4** or **250 × 4** entries per frame. [Open the schema and split guide →](docs/DATA_FORMAT.md)

<a id="experiments"></a>
## 🧪 Pick a research question

| Question | Where to start |
|:---|:---|
| 🗺️ Can a locator trained today recognize the same cell in a new session? | [Train and calibrate](localization/train_cross_session.py) · [Evaluate by split](localization/evaluate_models.py) |
| 🧬 How much device information survives in BFM? | [Five-seed CNN study](tools/repeat.py) · [Reference results](reference/cnn.csv) |
| 🛡️ How does the privacy objective preserve location information? | [Alternating optimization](localization/privacy_objective.py) · [Protocol and reported results](docs/REPRESENTATION.md) |
| 🎚️ What changes when an app receives probabilities or waits for repeated predictions? | [Seven output policies](experiments/run_release_policy_audit.py) · [Plot the comparison](experiments/plot_release_policy_audit.py) |
| 🧾 What happens after expiry, withdrawal or budget exhaustion? | [14 policy tests](experiments/test_capability_policy.py) · [Timing benchmark](experiments/benchmark_capability_policy.py) |

```bash
python tools/repeat.py cnn
python tools/repeat.py policies
```

Each command fetches its inputs, runs five seeds and writes JSON and CSV summaries under `runs/`. The policy study also produces PNG and PDF figures. [Full reproduction guide →](docs/REPRODUCTION.md)

> [!NOTE]
> This release covers the technical experiments. The privacy-learning module implements the published objective and demonstrates both update stages. The [representation table](reference/representation.csv) contains paper-reported values. The original probe runner and privacy-trained checkpoints are outside this release. The supplied checkpoints belong to the lighting replay. Participant records and the study interface are excluded.

<a id="tutorial"></a>
## 📡 Want to collect your own Wi-Fi feedback?

<div align="center">

### [📚 BFI Acquisition Tutorial ↗](https://github.com/NoWall-572/BFI-Acquisition-Tutorial)

[中文教程](https://github.com/NoWall-572/BFI-Acquisition-Tutorial)　·　[English walkthrough](https://github.com/NoWall-572/BFI-Acquisition-Tutorial/blob/main/Tutorial%20%28en%29.md)

</div>

Our companion tutorial walks through a Wi-Fi feedback capture setup with commodity equipment. Start there to understand **beamforming feedback information (BFI)** on the air. Come back here to inspect the reconstructed **beamforming feedback matrices (BFMs)**, train a locator and try different release policies. The [format guide](docs/DATA_FORMAT.md) explains what belongs in a recording.

🔐 Work with authorized testbeds and consenting occupants. Device labels describe collection sources. A device score can reflect both hardware and recording conditions. The capability demo enforces decisions in one process and keeps its state in memory.

<a id="citation"></a>
## 📖 Cite SenseScope

```bibtex
@inproceedings{huang2027sensescope,
  title     = {Who Gets to Know Where? Making Commodity {Wi-Fi} Sensing Privacy-Preserving and Negotiable in Shared Spaces},
  author    = {Huang, Ruiyang and Zheng, Lin and Liu, Fengrui and Zhang, Qian and Gao, Ning},
  booktitle = {Proceedings of the 2027 CHI Conference on Human Factors in Computing Systems},
  year      = {2027}
}
```

The [Apache-2.0 license](LICENSE) covers the code. See the [dataset card](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM) for data and checkpoint terms.

<div align="center">

⭐ **If SenseScope helps your research, star the [code](https://github.com/NoWall-572/SenseScope) and the [capture tutorial](https://github.com/NoWall-572/BFI-Acquisition-Tutorial).**

</div>
