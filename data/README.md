# Local data

From the repository root, run `python tools/fetch_data.py --subset sample` for one capture or `python tools/fetch_data.py --subset all` for all 203 files. [Dataset schema](../docs/DATA_FORMAT.md) · [Hugging Face](https://huggingface.co/datasets/NoWall-572/SenseScope-BFM)

The downloader places `bfm_dataset_40MHz/`, `bfm_dataset_80MHz/`, `models/` and `representation/` here as needed. Git ignores these directories.
