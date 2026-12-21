# 🛡️ How much device information survives calibration?

[Home](../README.md) · [Run experiments](../tools/representation.py) · [Training and probes](../localization/privacy_objective.py) · [Split loader](../localization/representation_data.py) · [Hugging Face](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM/tree/main/representation)

A lighting service receives one bit. Inside the locator, a 256-dimensional vector **z** still carries information about the device. We freeze the locator and train four classifiers to identify the device from **z**. We repeat the test on the preceding 2,048-dimensional convolutional features.

## 📊 Rebuild the paper table in seconds

From the repository root, run the following command with Python 3.12. This step uses the standard library and the [ten archived result files](../reference/representation/). It requires no download or training.

```bash
python tools/representation.py summary
```

The command verifies all eight rows against the [published results](../reference/representation.csv) and writes `runs/representation/summary/summary.csv`. The two pairs below compare ordinary and privacy-preserving target calibration.

| Band | Grid macro accuracy | Device balanced accuracy on **z** | Reduction on **z** |
|---|---:|---:|---:|
| 40 MHz | 81.60% → 80.22% | 77.03% → 50.09% | **26.94 points** |
| 80 MHz | 81.10% → 79.88% | 77.37% → 65.27% | **12.10 points** |

The reduction depends on the layer. After privacy training and calibration, device balanced accuracy on the earlier convolutional features was still **98.83%** at 40 MHz and **83.40%** at 80 MHz. Chance performance for three equally weighted devices is 33.33%. Device and recording conditions can both contribute to the scores.

### Reading a result file

1. Open [40 MHz, seed 42](../reference/representation/40MHz/seed_42.json). The two global models have their own entries. Each device in `targets` has ordinary and adversarial calibration entries.
2. For each checkpoint, read `location.macro_accuracy`. For each layer separately, take the largest test `balanced_accuracy` across the four probes under `attack.layers`. Balanced accuracy is the mean of the three device recalls.
3. For a calibrated condition, average these scores over the **three target checkpoints within the same seed**. Each locator is evaluated on its target device for grid prediction. Its probes see all three devices.
4. Compute the mean and sample standard deviation across seeds 42–46. Convert fractions to percentages and round at the end. The seeds share the same recordings and split. The reductions above subtract the displayed means.

## 🤗 Evaluate saved models and fit fresh probes

Install the [dependencies](../requirements.txt) for the commands below. The runner retrieves files from the pinned dataset revisions, checks SHA-256 and reuses local files. It selects CUDA when available. Add `--cpu` to choose CPU execution.

```bash
python -m pip install -r requirements.txt
python tools/representation.py evaluate --band 40 --seeds 42 --cpu
python tools/representation.py probe --band 40 --model global_adversarial --seeds 42 --cpu
```

`evaluate` reports localization on the full final pool alongside the original score for each checkpoint. `probe` also trains four independent device classifiers on each frozen layer. Inspect the scores under `runs/representation/evaluate/40MHz.json` and `runs/representation/probe/40MHz.json`. The second command above evaluates two global models. The last command probes one global model. The calibrated results in the table use separate models for each target.

| Band | Archived global baseline | Archived global privacy model | Target-specific locators |
|---|---:|---:|---|
| 40 MHz | 5 | 5 | Generate with `train` |
| 80 MHz | 5 | — | Generate with `train` |

The [checkpoint index](../assets/representation.json) lists all 15 archived global models. To evaluate them all, run `python tools/representation.py evaluate`. The per-seed records cover **all four conditions in both bands**, including the 80 MHz global privacy condition and the target-specific results. Use `train` to generate fresh weights for those conditions.

In the release check, CPU evaluation of the 15 checkpoints differed from the recorded grid macro accuracies by at most 0.011 percentage points. A fresh fit of the 40 MHz global privacy probes for seed 42 gave 44.44% on **z** and 98.65% on the convolutional features. The corresponding recorded scores were 44.42% and 98.66%. Independent probe fits start their own random sequence. Hardware and numerical kernels can also affect scores.

## 🏋️ Train from the recordings

```bash
python tools/representation.py smoke --band 40 --cpu
python tools/representation.py train --band 80 --seeds 42
```

- **Short run** · `smoke` uses real recordings with at most 6,000 frames per pool, one epoch per stage and seed 42 by default. Use it to check loading, training, calibration, probing and export.
- **Full run** · `python tools/representation.py train` trains both bands for all five seeds. Allow several GB of memory for the arrays and additional space for training. A CUDA GPU is recommended. Use `--band` and `--seeds 42 43` to run a smaller selection.
- **Outputs** · Each band and seed produces two global and six calibrated SafeTensors files plus `localization_metrics.json` under `runs/representation/<command>/<band>MHz/seed_<seed>/`. The command also writes `summary.csv`. A single seed leaves the SD fields blank. Use a new `--output-dir PATH` to keep repeated runs separate. The trainer refuses to overwrite an existing seed directory.
- **Offline runs** · Prefetch `python tools/fetch_data.py --subset training` for training or `python tools/fetch_data.py --subset representation` to include archived weights. Add `--offline` to the experiment command. A custom cache requires the same `--root PATH` on both commands.

## 🧩 Fixed partitions

[Two compressed block lists](DATA_FORMAT.md#representation-splits) preserve the assignments and within-pool frame order for all 544,957 frames. The split uses seed `20260812`. Consecutive 100-frame blocks stay together, including a shorter last block. Independent test recordings enter the final pool in full. For device–cell pairs without an independent test recording, held-out calibration blocks supply test frames.

| Band | Blocks | Base training | Calibration | Locator validation | Probe auxiliary | Final test |
|---|---:|---:|---:|---:|---:|---:|
| 40 MHz | 2,580 | 158,762 | 27,070 | 24,494 | 22,780 | 20,426 |
| 80 MHz | 2,956 | 182,359 | 30,314 | 28,226 | 26,836 | 23,690 |

### Training and model selection

The baseline uses Adam for up to 40 epochs at 1e−3. Ordinary calibration uses up to 30 epochs at 1e−4. Privacy training starts from the global baseline. Global and target stages use AdamW at 3e−5 for up to 15 and 20 epochs. A device classifier takes **z** and the one-hot true cell, with widths 281 → 128 → 64 → 3. It takes five AdamW updates at 1e−3 for each locator update.

The global utility loss is location cross-entropy. Adaptation adds 0.75 times the location loss on device-balanced replay examples to the target calibration loss. The four privacy terms encourage a uniform conditional device posterior, align global device moments, align device means within each cell and keep each cell compact. Their respective weights are 3, 0.10, 2 and 0.20.

During privacy training, selection favors lower validation device scores among checkpoints within two percentage points of baseline localization validation accuracy or better. If none qualify, the fallback penalizes each unit of localization loss by a factor of ten. Final test frames stay out of checkpoint selection.

### Frozen-feature probes

Within each cell, subsample equal numbers from all three devices, capped at 500 per device for the auxiliary pool. Split auxiliary frames approximately 80/20 within each device–cell group for fitting and validation. Standardize each feature using the fitting partition. Fit a linear classifier, an MLP, a deep MLP and a deep MLP conditioned on the true cell. Each uses up to 50 epochs with validation patience 8. Evaluate on the device-balanced final sample, with no per-cell cap. The strongest test score is an empirical comparison across these four probes.
