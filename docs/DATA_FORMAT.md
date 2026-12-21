# 📡 Reading SenseScope-BFM

[Home](../README.md) · [Dataset](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM) · [File index](../assets/manifest.json)

Run `python tools/fetch_data.py --subset sample` from the repository root. The smallest test capture contains 30 frames from cell 16. Load it with NumPy and inspect the first frame.

```python
import json
import numpy as np

with np.load("data/bfm_dataset_40MHz/C4/0531_C4_test_16.npz", allow_pickle=False) as z:
    frames = z["features"]
    metadata = json.loads(z["metadata_json"][0])
    print(frames.shape, frames.dtype)  # (30, 122, 4) complex64
    print(abs(frames[0, :5, 0]))       # magnitudes on five subcarriers
```

## One file per capture

`bfm_dataset_{band}MHz/{code}/DDDD_CC_{kind}_{grid}.npz` identifies the band, collection code, device code, recording type and one-based cell. A leading zero on a grid number has no effect. The `Loc` recordings cover all 25 positions for each device. The separate `test` recordings cover a subset. Capture order within each file is preserved.

| Band | Tablet | Phone | Laptop | Calibration | Independent test |
|---|---|---|---|---:|---:|
| 40 MHz | 2A | C4 | 75 | 75 files · 251,375 frames | 12 files · 2,157 frames |
| 80 MHz | 08 | 1C | 75 | 75 files · 288,230 frames | 16 files · 3,195 frames |

The [loader](../experiments/bfm_data.py) derives the canonical device from the short code. Use the manifest or path for the cell and device. In 57 recordings the original device labels differ from the canonical experiment mapping. The [audit](../experiments/audit_dataset.py) reports them as `embedded_device_label_not_canonical`. Reassigning the same numeric ID across packages can also change label order. Compare named classes.

| Array | Storage | Use |
|---|---|---|
| `features` | complex64, (N, 122, 4) or (N, 250, 4) | Model input |
| `metadata_json` | Unicode, (N,) | Decode each row with `json.loads` for grouping |
| `label_dev`, `label_loc` | int32, (N,) | Original builder labels retained for auditing |
| `label_grid`, `label_position` | int32, (N,), 80 MHz only | Original grid and position annotations |

At 40 MHz, decoded metadata is a string such as `0524_1`. The suffix identifies the subposition for calibration files and can encode the grid in test files. At 80 MHz it is a dictionary with `date`, `device`, `grid`, `position`, `position_name` and `packet_idx`. Some test labels use −1. Keep these fields, the filename and all other labels out of the model inputs.

## Two input representations

- **Native resolution** — `localization/bfm_localization.py` stacks real and imaginary parts into 2 × S × 4 and standardizes each frame using its mean and standard deviation plus 1e−6.
- **Resampled** — `experiments/bfm_data.py` linearly interpolates to 64 subcarrier positions, concatenates the two components and returns 512 real values. The CNN reshapes these into 64 × 8 and standardizes each channel with training statistics.

For a custom recording, start with the [BFI acquisition tutorial](https://github.com/NoWall-572/BFI-Acquisition-Tutorial). The tutorial covers capture. This repository starts at reconstructed complex matrices. Use `numpy.savez_compressed` and store one JSON-encoded metadata string per frame. Use a separate directory and `load_records` to explore your data. The published training protocols check file coverage against the release manifest.

<a id="representation-splits"></a>
## 🧩 Representation splits

Run `python tools/fetch_data.py --subset splits` for both compressed CSV files. Each row in `data/representation/{band}MHz/blocks.csv.gz` assigns one contiguous block to a pool in the [representation protocol](REPRESENTATION.md).

| Field | Meaning |
|---|---|
| `source_file` | NPZ path relative to the data root |
| `block_id` | Zero-based block within that recording |
| `start`, `stop` | Frame indices in the recording, including `start` and excluding `stop` |
| `split` | `base_train`, `calibration_pool`, `localization_validation`, `attacker_auxiliary` or `final_test` |

Each block begins at `100 * block_id`. The final block may contain fewer than 100 frames. Preserve CSV order and increasing frame index within each block to reproduce the original order in each pool. The [loader](../localization/representation_data.py) checks that each block occurs once, every independent capture is reserved for final testing and pool sizes match the [index](../assets/representation.json). Device labels 0, 1, 2 correspond to `75, 2A, C4` at 40 MHz and `75, 08, 1C` at 80 MHz.

`data/representation/{band}MHz/{model}/seed_{seed}.safetensors` contains the global locator parameters. The archived conditions are `global_only` at both bandwidths and `global_adversarial` at 40 MHz. Lighting replay uses the separate `data/models/` directory.

## File integrity

`tools/fetch_data.py` pins the [recordings and lighting models](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM/tree/50f9731133db8172f98f8d60844f10174e3d035f) and the [representation files](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM/tree/12a69ab57ce2fe0997ac6e53941acbc20155c7a9/representation) separately. It checks size and SHA-256 for each selected file. Pass `--offline` to verify the local copy without network access. Files are excluded by Git rules. The SafeTensors checkpoints contain model parameters only.
