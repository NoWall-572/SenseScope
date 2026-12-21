"""Check loading, portable sampling, and model dimensions with synthetic frames."""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "localization"))
from bfm_data import discover_files, load_sampled_vectors
from bfm_localization import WiFiLocNet, feature_to_tensor


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory(prefix="bfm_smoke_") as directory:
        base = Path(directory)
        roots = [base / "first_copy", base / "relocated_copy"]
        for bandwidth, suffix, subcarriers in [(40, "2A", 122), (80, "08", 250)]:
            records = []
            for index in range(8):
                frame = (rng.normal(size=(subcarriers, 4)) + 1j * rng.normal(size=(subcarriers, 4))).astype(np.complex64)
                records.append({"features": frame, "metadata": {"date": "0000", "position": index % 5 + 1}})
            for root in roots:
                path = root / f"bfm_dataset_{bandwidth}MHz" / suffix / f"0000_{suffix}_Loc_1.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, features=np.stack([r["features"] for r in records]),
                         metadata_json=[json.dumps(r["metadata"]) for r in records])
        first, second = (discover_files(root) for root in roots)
        assert len(first) == len(second) == 2
        for a, b in zip(first, second):
            x, indices = load_sampled_vectors(a, limit=4, seed=7, bins=64, feature_mode="raw_ri")
            moved_x, moved_indices = load_sampled_vectors(b, limit=4, seed=7, bins=64, feature_mode="raw_ri")
            assert x.shape == (4, 512) and np.isfinite(x).all()
            np.testing.assert_array_equal(indices, moved_indices)
            np.testing.assert_array_equal(x, moved_x)
        model = WiFiLocNet().eval()
        for subcarriers in (122, 250):
            frame = np.ones((subcarriers, 4), dtype=np.complex64) * (1 + 2j)
            x = torch.from_numpy(feature_to_tensor(frame, subcarriers)).unsqueeze(0).repeat(2, 1, 1, 1)
            with torch.no_grad():
                prediction = model(x)
            assert prediction.shape == (2, 25) and torch.isfinite(prediction).all()
    print("PASS: synthetic frame loading, 512-D features, relocation-invariant sampling, and 25-grid model outputs.")


if __name__ == "__main__":
    main()
