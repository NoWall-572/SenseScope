# 🛡️ Device privacy inside the locator

[Home](../README.md) · [PyTorch objective](../localization/privacy_objective.py) · [Reported results](../reference/representation.csv)

A lighting service exposes one bit, but its internal features may still distinguish devices. This experiment asks how much device information remains in the 256-dimensional representation **z** used for localization.

## Results reported in the paper

The CSV records percentages, with the mean and sample SD over seeds 42–46. The table below compares ordinary target fine-tuning with the pipeline that maintains the privacy objective during global training and calibration.

| Band | Grid accuracy | Device probe BA on z | Change in probe BA |
|---|---:|---:|---:|
| 40 MHz | 81.60 → 80.22 | 77.03 → 50.09 | −26.94 points |
| 80 MHz | 81.10 → 79.88 | 77.37 → 65.27 | −12.10 points |

The early 2,048-dimensional convolutional features still gave 98.83% and 83.40% device balanced accuracy in the protected pipeline. The measured reduction applies to the later representation. The three-device chance level is 33.33%.

## Training and evaluation protocol

Each bandwidth has a separate set of device labels. The data split uses seed `20260812` and consecutive 100-frame blocks within calibration files. Whole blocks go to separate pools. All frames from independent test captures enter the final pool. For cells without an independent test file, held-out calibration blocks provide test frames.

| Band | Global training | Calibration | Locator validation | Probe auxiliary | Final test |
|---|---:|---:|---:|---:|---:|
| 40 MHz | 158,762 | 27,070 | 24,494 | 22,780 | 20,426 |
| 80 MHz | 182,359 | 30,314 | 28,226 | 26,836 | 23,690 |

The baseline trains a global locator for up to 40 epochs with Adam at 1e−3. Location-only fine-tuning runs for up to 30 epochs at 1e−4. The adversarial global and adaptation stages run for up to 15 and 20 epochs, respectively, with AdamW at 3e−5 for the locator. A conditional device head takes the representation and the one-hot true grid. Its layer widths are 281 → 128 → 64 → 3. It uses a learning rate of 1e−3. Each locator update follows five device-head updates. The maximum gradient norm is 5.

The utility term is location cross-entropy for global training. During adaptation it is calibration loss plus 0.75 times device-balanced replay loss. Four additional terms encourage a uniform conditional device posterior, align global device moments, align within-grid device means and keep each grid compact. Their weights are 3, 0.10, 2 and 0.20.

The probe pool is split 80/20 within each device–grid group. Independent linear, MLP, deep MLP and grid-conditional deep MLP probes evaluate frozen checkpoints with equal samples per device–grid group. Each adapted checkpoint processes all three devices, with results averaged across the three target checkpoints. The paper reports the strongest post-hoc device balanced accuracy.

## Executable scope

```bash
python localization/privacy_objective.py
```

The release includes a reference implementation of the published loss and alternating update. It exercises global and calibration steps on synthetic minibatches at both resolutions. `PrivacyUpdate.step` accepts zero-based grid and device labels. During adaptation, pass the calibration rows first and append a balanced replay minibatch.

The original block assignment manifest, privacy-trained checkpoints and end-to-end probe harness are outside this release. The table above transcribes the paper. The synthetic check only tests the implementation. The archived lighting locators use a separate protocol.
