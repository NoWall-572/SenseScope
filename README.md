<div align="center">

<img src="assets/sensescope.svg" width="100%" alt="SenseScope — Wi-Fi feedback reaches a 25-cell locator and a hallway light receives one region bit.">

### Who Gets to Know Where? Making Commodity Wi-Fi Sensing<br>Privacy-Preserving and Negotiable in Shared Spaces

**Ruiyang Huang · Lin Zheng · Fengrui Liu · Qian Zhang · Ning Gao**

[![ACM CHI 2027](https://img.shields.io/badge/ACM_CHI_2027-Accepted-146c68?style=flat-square)](#citation)
[![Hugging Face dataset](https://img.shields.io/badge/🤗_Hugging_Face-544%2C957_frames-ffc857?style=flat-square)](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM)
[![Zenodo archives](https://img.shields.io/badge/Zenodo-2_archives-385b82?style=flat-square)](#zenodo)
[![Python](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-cc4d38?style=flat-square&logo=pytorch&logoColor=white)](localization/bfm_localization.py)
[![Code license](https://img.shields.io/badge/Code-Apache_2.0-5455a2?style=flat-square)](LICENSE)

[⚡ Quick start](#quickstart) · [🤗 Dataset](#dataset) · [🧪 Experiments](#experiments) · [🛡️ Device privacy](#privacy) · [📡 Capture tutorial](#tutorial) · [📖 Cite](#citation) · [🇨🇳 中文指南](docs/README.zh-CN.md)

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

[**SenseScope-BFM**](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM) contains **178 recordings**, **8 lighting locators**, **2 split manifests** and **15 global checkpoints for the representation study**. This repository holds the code and a small file index. Pick the smallest download that fits your experiment.

| 🎒 What you want | Command | Payload |
|:---|:---|---:|
| 🔎 Inspect 30 real frames | `python tools/fetch_data.py --subset sample` | 21.8 KB |
| 💡 Replay only | `python tools/fetch_data.py --subset replay` | 28.62 MB |
| 📻 Train at 40 MHz | `python tools/fetch_data.py --subset captures --band 40` | 348.13 MB |
| 📶 Train at 80 MHz | `python tools/fetch_data.py --subset captures --band 80` | 478.29 MB |
| 🧩 Inspect both split manifests | `python tools/fetch_data.py --subset splits` | 21.3 KB |
| 🏋️ Train representations in both bands | `python tools/fetch_data.py --subset training` | 826.44 MB |
| 🔬 Refit probes on archived weights | `python tools/fetch_data.py --subset representation` | 863.95 MB |
| 🗃️ All recordings, splits and checkpoints | `python tools/fetch_data.py --subset all` | 883.96 MB |

The first run fetches the selected files from pinned revisions. Later runs reuse verified files in `data/`. Each NPZ preserves complex64 matrices with **122 × 4** or **250 × 4** entries per frame. [Open the schema and split guide →](docs/DATA_FORMAT.md)

<a id="experiments"></a>
## 🧪 Pick a research question

| Question | Where to start |
|:---|:---|
| 🗺️ Can a locator trained today recognize the same cell in a new session? | [Train and calibrate](localization/train_cross_session.py) · [Evaluate by split](localization/evaluate_models.py) |
| 🧬 How much device information survives in BFM? | [Five-seed CNN study](tools/repeat.py) · [Reference results](reference/cnn.csv) |
| 🛡️ How does the privacy objective preserve location information? | [Train and probe](tools/representation.py) · [Training code](localization/privacy_objective.py) · [Results](docs/REPRESENTATION.md) |
| 🎚️ What changes when an app receives probabilities or waits for repeated predictions? | [Seven output policies](experiments/run_release_policy_audit.py) · [Plot the comparison](experiments/plot_release_policy_audit.py) |
| 🧾 What happens after expiry, withdrawal or budget exhaustion? | [14 policy tests](experiments/test_capability_policy.py) · [Timing benchmark](experiments/benchmark_capability_policy.py) |

```bash
python tools/repeat.py cnn
python tools/repeat.py policies
```

Each command fetches its inputs, runs five seeds and writes JSON and CSV summaries under `runs/`. The policy study also produces PNG and PDF figures. [Full reproduction guide →](docs/REPRODUCTION.md)

<a id="privacy"></a>
## 🛡️ Can a classifier still tell the devices apart?

Freeze the locator after calibration. Give a classifier the 256 hidden features it uses to predict a cell. Can it identify which of the three devices produced the frame?

| Band | Device balanced accuracy after ordinary calibration | With privacy training | Reduction | Grid macro accuracy |
|:---|---:|---:|---:|---:|
| 📻 40 MHz | 77.03% | **50.09%** | **26.94 points** | 81.60% → 80.22% |
| 📶 80 MHz | 77.37% | **65.27%** | **12.10 points** | 81.10% → 79.88% |

🧮 **Rebuild all eight paper rows** from [ten per-seed records](reference/representation/). This takes only the Python standard library.

```bash
python tools/representation.py summary
```

🔬 **Run a new experiment** after installing the dependencies. The first command fits four probes on each of two layers of a frozen global model. The second trains and calibrates new locators for all three targets in a short run on real recordings.

```bash
python tools/representation.py probe --band 40 --model global_adversarial --seeds 42 --cpu
python tools/representation.py smoke --band 40 --cpu
```

[**Explore the full training protocol →**](docs/REPRESENTATION.md) Compare the two feature layers, inspect the fixed splits or run `python tools/representation.py train` for both bands and all five seeds. The 15 archived models cover both global baselines and the 40 MHz global privacy condition. Training exports all global and target-specific weights.

<a id="tutorial"></a>
## 📡 Want to collect your own Wi-Fi feedback?

<div align="center">

### [📚 BFI Acquisition Tutorial ↗](https://github.com/NoWall-572/BFI-Acquisition-Tutorial)

[中文教程](https://github.com/NoWall-572/BFI-Acquisition-Tutorial)　·　[English walkthrough](https://github.com/NoWall-572/BFI-Acquisition-Tutorial/blob/main/Tutorial%20%28en%29.md)

</div>

Our companion tutorial walks through a Wi-Fi feedback capture setup with commodity equipment. Start there to understand **beamforming feedback information (BFI)** on the air. Come back here to inspect the reconstructed **beamforming feedback matrices (BFMs)**, train a locator and try different release policies. The [format guide](docs/DATA_FORMAT.md) explains what belongs in a recording.

🔐 Work with authorized testbeds and consenting occupants. Device labels describe collection sources. A device score can reflect both hardware and recording conditions. The capability demo enforces decisions in one process and keeps its state in memory.

<a id="zenodo"></a>
## 🗄️ Zenodo archives

Cite the [CHI paper](#citation) and the version DOI for each artifact you use. For offline experiments, extract all 18 data ZIP files into the same directory and follow the included README.

| Artifact | Public snapshot | Version DOI | Archive license |
|:---|:---|:---|:---|
| 💻 Code and reference results | [GitHub · `246aeb333f96`](https://github.com/NoWall-572/SenseScope/tree/246aeb333f96d0104ea08985790d1118dd7aaaa1265aced2e41bb06d6022b501) | [10.5281/zenodo.25500294](https://doi.org/10.5281/zenodo.25500294) | [Apache-2.0](LICENSE) |
| 📡 BFM recordings, splits and checkpoints | [Hugging Face · `12a69ab57ce2`](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM/tree/12a69ab57ce2fe0997ac6e53941acbc20155c7a9) | [10.5281/zenodo.25500296](https://doi.org/10.5281/zenodo.25500296) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

The [quick start](#quickstart) downloads files directly from Hugging Face. No Zenodo account is needed.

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
