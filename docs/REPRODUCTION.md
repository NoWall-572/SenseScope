# 🧪 Reproducing the technical experiments

[Home](../README.md) · [Data format](DATA_FORMAT.md) · [Representation protocol](REPRESENTATION.md)

Use Python 3.12 and run all commands from the repository root after installing `requirements.txt`. The CPU path was tested on Windows. Start with `python tools/replay.py` if you only want the lighting results.

## 1. Replay the independent captures

```bash
python tools/replay.py
python tools/replay.py --band 40 --offline
```

Each run writes `runs/replay.json`, replacing the last report. Set `--output runs/replay40.json` to keep another copy. Only files marked `test` enter this experiment. For every frame the 25-cell locator chooses a cell and the service authorizes one query. Rows of each confusion matrix are true regions, columns are returned regions. Balanced accuracy is the average of the two recalls.

The [reference report](../reference/replay.json) gives 57.94% and 60.44% for global and calibrated locators at 40 MHz, and 65.04% and 66.78% at 80 MHz. The replay uses eight fixed checkpoints. The directly trained binary CNN in the policy comparison is a separate predictor.

## 2. Inspect the data and evaluate the 25-cell locator

```bash
python tools/fetch_data.py --subset all
python experiments/audit_dataset.py
python localization/evaluate_models.py --data-root data --cpu
```

The evaluator writes `runs/evaluation/results/reevaluated_accuracy.csv`, confusion matrices and figures. It samples at most 800 calibration frames per file with seed 42. For a device and cell with a separate test recording, that file supplies evaluation frames. Otherwise a 10% holdout from the sampled calibration frames supplies them. The two sources have separate top-1 accuracy columns. Overall accuracy and grid balanced accuracy combine the sources.

The release check used 7,197 frames at 40 MHz and 7,915 at 80 MHz. Six of the eight mixed-split top-1 scores agreed with the paper at two decimals. The 40 MHz global locator scored 57.37% here and 57.40% in the paper. The 80 MHz locator for device 08 scored 59.39% here and 59.43% in the paper. The differences are two frames and one frame, respectively. The [lighting replay](../reference/replay.json) matches all four published region scores at two decimals.

Train new models or predict one file:

```bash
python localization/train_cross_session.py --data-root data --output-dir runs/trained --bandwidth both --cpu
python localization/evaluate_models.py --data-root data --model-root runs/trained --output-dir runs/trained_eval --cpu
python localization/predict.py --checkpoint data/models/40MHz/adapted_C4.safetensors --input data/bfm_dataset_40MHz/C4/0531_C4_test_16.npz --bandwidth 40 --output-csv runs/prediction.csv --cpu
```

Global training runs for 20 epochs. Each device-specific locator starts from the global weights and fine-tunes on 10% of that device's training frames per cell for 10 epochs. Remove `--cpu` to allow CUDA. Keep the downloaded weights in `data/` separate from training outputs.

## 3. Reproduce the CNN baselines

```bash
python tools/repeat.py cnn
```

This downloads both bands, trains four models per seed and writes `runs/cnn/summary.csv` plus per-seed JSON. Compare with [reference/cnn.csv](../reference/cnn.csv). Scores below are percentages, mean ± sample SD over five runs.

| Task | 40 MHz | 80 MHz |
|---|---:|---:|
| Device / collection source BA | 99.99 ± 0.02 | 71.77 ± 4.90 |
| Cell BA on independent captures | 7.35 ± 2.74 | 14.77 ± 2.68 |

The source experiment divides the 25 cells into 1–15 for training, 16–20 for validation and 21–25 for testing. The cell experiment trains on calibration subpositions 1–4, validates on 5 and evaluates the separate test captures. Training uses up to 128 frames per file, 64 interpolation bins, a batch size of 256 and at most 12 epochs with patience 4. Balanced accuracy averages recall over classes present in the evaluation split.

For a single seed at 40 MHz, use the shorter path below.

```bash
python tools/fetch_data.py --subset captures --band 40
python experiments/run_cnn_oracles.py --tasks identity40,location40 --seed 20260802
```

The five seeds run from 20260802 through 20260806. They vary sampling and optimization on the same recordings. The original sampling logic incorporated the installation path. [Fixed per-capture offsets](../assets/sampling_offsets.json) preserve those selections after relocation. The repeat runner sets an eight-thread limit for PyTorch. Floating-point results may vary across hardware and builds.

## 4. Compare seven output policies

To plot the archived five-seed results without training, use the following command.

```bash
python experiments/plot_release_policy_audit.py --input reference/release_policy_multiseed_summary.json --output-dir runs/figures
```

To rerun the full 80 MHz comparison, use `python tools/repeat.py policies`. This trains a binary region CNN, compares hard labels, full probabilities, temperature scaling, two quantizers and two dwell rules, and writes figures and tables under `runs/policies/`. Training and evaluation can take substantially longer than replay.

The CNN trains on subpositions 1–3 and uses subposition 4 for early stopping. The output analysis uses ordered prefixes of up to 128 frames per capture from subpositions 4 and 5 for fitting and validation. The independent captures supply final test frames. Query windows of 1, 5, 10, 20 and 50 frames stay within one file. Dwell rules explicitly expose abstentions. End-to-end utility counts abstention as incorrect.

Further analyses after downloading both bands:

```bash
python experiments/run_baselines.py --feature-mode raw_ri
python experiments/run_metadata_baseline.py
python experiments/run_coarse_leakage.py --policy row2 --bandwidths 40,80
python experiments/check_feature_isolation.py
```

Standalone scripts default to `experiments/results/`. The metadata baseline audits collection-side shortcuts. Device and collection context partly co-vary.

## 5. Measure device information in frozen features

```bash
python tools/representation.py summary
python tools/representation.py evaluate --band 40 --seeds 42 --cpu
python tools/representation.py probe --band 40 --model global_adversarial --seeds 42 --cpu
python tools/representation.py smoke --band 40 --cpu
```

`summary` rebuilds the eight reported rows from ten per-seed records without downloading captures. `evaluate` loads archived global weights and checks grid accuracy on the final pool. `probe` fits a new four-classifier suite on each of two layers. `smoke` trains and calibrates eight locators on capped pools for one epoch per stage. The outputs live in separate command directories under `runs/representation/`.

For all four conditions, use `python tools/representation.py train`. The [representation guide](REPRESENTATION.md) explains the fixed split, training schedule, checkpoint coverage and aggregation across target devices and seeds.

## 6. Check the implementation

```bash
python -m unittest discover -s experiments -v
python -m unittest discover -s tests -v
python tools/smoke_test.py
python localization/privacy_objective.py
python experiments/benchmark_capability_policy.py
```

The first 14 tests exercise the service contract. Eleven offline tests cover inventory, split integrity and order, safe loading, objective arithmetic and the reported table. The standalone smoke test and objective check use synthetic examples. Timing measurements cover in-process policy operations.

## 7. Work offline

The downloader accepts `--root PATH`. Pass the same path to `tools/replay.py`, `tools/representation.py` and `tools/repeat.py` with `--root`, to the standalone experiment scripts with `--material-root`, or to the locator scripts with `--data-root`. Pre-fetch the required subset and append `--offline` to the download, replay, representation or repeat command. The loader rejects incomplete training sets, so downloading the replay subset alone cannot silently change the training protocol.
