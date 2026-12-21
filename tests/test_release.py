"""Offline tests for the public data and experiment interfaces."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("tools", "experiments", "localization")]

from fetch_data import INDEX, select_files, verified, fetch
from bfm_data import SAMPLING_OFFSETS, discover_files, load_records, parse_bfm_file
from privacy_objective import penalties


class ReleaseTests(unittest.TestCase):
    def test_inventory(self):
        rows = select_files("both", "all")
        self.assertEqual(len({r["path"] for r in rows}), 203)
        self.assertEqual(len(INDEX["models"]), 8)
        self.assertEqual(sum(r["frames"] for r in INDEX["captures"]), 544957)
        for r in INDEX["captures"]:
            f = parse_bfm_file(Path(r["path"]))
            self.assertEqual((f.grid, f.kind, f.bandwidth_mhz, f.canonical_device),
                             (r["grid"], r["kind"], r["band"], r["device"]))
            self.assertIn(f.path.stem, SAMPLING_OFFSETS)

    def test_selective_replay(self):
        for band, count, frames in [("40", 12, 2157), ("80", 16, 3195)]:
            rows = select_files(band, "replay")
            self.assertEqual(len(rows), count + 4)
            self.assertEqual(sum(r.get("frames", 0) for r in rows), frames)
            self.assertFalse(any(r.get("kind") == "loc" for r in rows))

    def test_offline_requires_files(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, "offline"):
                fetch("40", "sample", root, offline=True)
            with self.assertRaisesRegex(ValueError, "complete"):
                discover_files(Path(root), [40])

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "example"
            row = dict(bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())
            f.write_bytes(b"abc")
            self.assertTrue(verified(f, row))
            f.write_bytes(b"abd")
            self.assertFalse(verified(f, row))

    def test_npz_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "example.npz"
            for meta in ("0000_1", {"date": "0000", "position": "1"}):
                np.savez(f, features=np.ones((1, 122, 4), dtype=np.complex64),
                         metadata_json=[json.dumps(meta)], label_loc=[0])
                self.assertEqual(load_records(f)[0]["metadata"], meta)
            np.savez(f, features=np.array([{}], dtype=object), metadata_json=["{}"])
            with self.assertRaises(ValueError):
                load_records(f)

    def test_objective(self):
        # Two devices at one cell with scalar features 0 and 2.
        terms = penalties(torch.tensor([[0.], [2.]]), torch.tensor([0, 0]),
                          torch.tensor([0, 1]), torch.zeros(2, 3))
        np.testing.assert_allclose([v.item() for v in terms], [np.log(3), 2, 4, 1], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
