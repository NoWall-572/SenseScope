"""Offline checks for per-seed results, public weights and frame partitions."""

import csv
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("tools", "localization")]

from fetch_data import select_files
from privacy_objective import csi_to_tensor
from representation import COLUMNS, PAPER_SEEDS, archived, measure, summarize
from representation_data import load_pools, read_blocks


class RepresentationTests(unittest.TestCase):
    def test_coverage(self):
        rows = select_files("both", "representation")
        self.assertEqual(len(rows), 195)
        self.assertEqual(len(select_files("both", "training")), 180)
        self.assertEqual(len(select_files("both", "replay")), 36)
        checkpoints = {(r["band"], r["model"], r["seed"]) for r in rows if "seed" in r}
        self.assertEqual(
            checkpoints,
            {
                (band, model, seed)
                for band, model in [
                    (40, "global_only"),
                    (40, "global_adversarial"),
                    (80, "global_only"),
                ]
                for seed in PAPER_SEEDS
            },
        )
        selected = select_files(
            "40", "representation", seeds=[44], model="global_adversarial"
        )
        self.assertEqual([r["seed"] for r in selected if "seed" in r], [44])
        with self.assertRaisesRegex(ValueError, "No matching"):
            select_files("80", "representation", model="global_adversarial")
        for split in select_files("both", "splits"):
            frames = [
                r["frames"]
                for r in rows
                if r["band"] == split["band"] and "frames" in r
            ]
            self.assertEqual(sum(frames), sum(split["counts"].values()))
            self.assertEqual(sum((f + 99) // 100 for f in frames), split["blocks"])

    def test_published_table(self):
        table = [list(COLUMNS)]
        for band in (40, 80):
            table.extend(
                summarize(band, [archived(band, seed) for seed in PAPER_SEEDS])
            )
        with (ROOT / "reference/representation.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(table, list(csv.reader(f)))

    def test_incomplete_run(self):
        run = archived(40, 42)
        del run["targets"]["2A"]
        with self.assertRaisesRegex(ValueError, "target"):
            summarize(40, [run])
        del run["global_only"]["attack"]["layers"]["hidden"]["mlp"]
        with self.assertRaisesRegex(ValueError, "probe suite"):
            measure(run["global_only"])


class BlockTests(unittest.TestCase):
    name = "bfm_dataset_40MHz/75/0426_75_Loc_1.npz"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rows = [
            {"path": self.name, "band": 40, "grid": 1, "frames": 103, "kind": "loc"},
            {
                "path": "blocks.csv.gz",
                "band": 40,
                "blocks": 2,
                "counts": {"base_train": 103},
            },
        ]

    def write_blocks(self, *lines):
        with gzip.open(self.root / "blocks.csv.gz", "wt", encoding="utf-8") as stream:
            stream.write("source_file,block_id,start,stop,split\n")
            for line in lines:
                stream.write(f"{self.name},{line}\n")

    def test_order_and_partial_block(self):
        self.write_blocks("1,100,103,base_train", "0,0,100,base_train")
        capture = self.root / self.name
        capture.parent.mkdir(parents=True)
        features = (
            np.random.default_rng(42).normal(size=(103, 122, 4)).astype(np.complex64)
        )
        np.savez(capture, features=features)
        x, y, device, _ = load_pools(self.root, 40, self.rows, ["base_train"])[
            "base_train"
        ]
        np.testing.assert_array_equal(y, 0)
        np.testing.assert_array_equal(device, 0)
        for i, frame in enumerate([100, 101, 102, *range(100)]):
            np.testing.assert_array_equal(x[i], csi_to_tensor(features[frame]))

    def test_reject_invalid_partitions(self):
        good = "0,0,100,base_train"
        for invalid in [(), (good,), ("1,99,103,base_train",), ("1,100,103,unknown",)]:
            with self.subTest(invalid=invalid):
                self.write_blocks(good, *invalid)
                with self.assertRaises(ValueError):
                    read_blocks(self.root, 40, self.rows)
        self.rows[0]["kind"] = "test"
        self.write_blocks(good, "1,100,103,base_train")
        with self.assertRaisesRegex(ValueError, "Invalid partition"):
            read_blocks(self.root, 40, self.rows)


if __name__ == "__main__":
    unittest.main()
