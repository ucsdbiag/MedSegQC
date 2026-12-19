"""Checks that need neither a GPU nor a dataset."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from medsegqc.data import read_index, read_mask
from medsegqc.model import ORGANS, MedSegQCNet
from medsegqc.preprocess import bbox_slices, crop_to_grid, dice
from medsegqczoo.corruptions import corrupt, stratum
from medsegqczoo.store import FIELDNAMES, MaskShardWriter, open_index


def ball(shape=(60, 70, 50), center=(30, 35, 25), r=12):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2 <= r * r).astype(np.float32)


class PreprocessTests(unittest.TestCase):
    def test_bbox_margin(self):
        s = bbox_slices(ball())
        self.assertEqual((s[0].start, s[0].stop), (30 - 12 - 8, 30 + 12 + 8 + 1))

    def test_crop_shapes_and_dice(self):
        gt = ball()
        img, (g, p) = crop_to_grid(np.random.rand(*gt.shape).astype(np.float32), gt, [gt])
        self.assertEqual(img.shape, (160, 160, 160))
        self.assertEqual(dice(p, g), 1.0)
        self.assertEqual(dice(np.zeros(5), np.zeros(5)), 1.0)
        self.assertAlmostEqual(dice(np.ones(4), np.array([1, 1, 0, 0])), 2 * 2 / 6, places=5)


class CorruptionTests(unittest.TestCase):
    def test_deterministic(self):
        gt = ball()
        for s in range(12):
            a = corrupt(gt, np.random.default_rng(7), s)
            b = corrupt(gt, np.random.default_rng(7), s)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.shape, gt.shape)

    def test_stratum_range(self):
        self.assertIn(stratum("s0001", 0, "liver"), range(12))


class ModelTests(unittest.TestCase):
    def test_forward(self):
        net = MedSegQCNet().eval()
        with torch.no_grad():
            out = net(torch.zeros(1, 2, 64, 64, 64))
        self.assertEqual(out["dice"].shape, (1,))
        self.assertEqual(out["organ_logits"].shape, (1, len(ORGANS)))
        self.assertTrue(0 <= float(out["dice"]) <= 1)


class StoreTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            mask = (np.random.rand(160, 160, 160) > 0.5).astype(np.uint8)
            with MaskShardWriter(Path(d) / "h5") as w:
                path, idx = w.append(mask, "s0001", 3, -1, "train", 0.5)
            f, index = open_index(Path(d) / "index.csv")
            index.writerow({k: "" for k in FIELDNAMES} | {"split": "train", "organ_idx": 3,
                                                        "pred_h5_path": path, "pred_h5_index": idx})
            f.close()
            row = read_index(str(Path(d) / "index.csv"), "train")[0]
            np.testing.assert_array_equal(read_mask(row["pred_h5_path"], row["pred_h5_index"]), mask)


if __name__ == "__main__":
    unittest.main()
