"""Training / evaluation samples read from a MedSegQCZoo CSV index."""
from __future__ import annotations

import csv
import hashlib
from typing import List, Optional

import h5py
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import crop_to_grid, dice, zscore


def row_seed(base_seed: int, idx: int, subject_id: str, repeat: int = 0) -> int:
    h = int(hashlib.md5(subject_id.encode("utf-8")).hexdigest()[:8], 16)
    return (base_seed + idx * 100003 + h + repeat * 104729) % (2**31)


def read_index(csv_path: str, split: Optional[str] = None) -> List[dict]:
    """Rows of a zoo CSV, optionally restricted to one split, in file order."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if split is None or r["split"] == split]
    for r in rows:
        r["organ_idx"] = int(r["organ_idx"])
        r["pred_h5_index"] = int(r["pred_h5_index"])
    return rows


def read_mask(h5_path: str, idx: int) -> np.ndarray:
    with h5py.File(h5_path, "r", locking=False) as f:
        return (np.asarray(f["pred_160"][idx]) > 0.5).astype(np.float32)


class QCDataset(Dataset):
    """``x`` = [z-scored image, mask] on the 160^3 grid of the ground-truth box; ``dice`` is
    recomputed on that grid. ``augment`` adds N(0, 0.05) noise to the image channel."""

    def __init__(self, rows: List[dict], augment: bool = False, seed: int = 42):
        self.rows = rows
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        image = nib.load(r["image_path"]).get_fdata().astype(np.float32)
        gt = (nib.load(r["gt_path"]).get_fdata().astype(np.float32) > 0.5).astype(np.float32)
        image, (gt160,) = crop_to_grid(image, gt)
        mask = read_mask(r["pred_h5_path"], r["pred_h5_index"])

        image = zscore(image)
        if self.augment:
            rng = np.random.default_rng(row_seed(self.seed, idx, r["subject_id"]) + 17)
            image = image + rng.normal(0, 0.05, image.shape).astype(np.float32)

        return {
            "x": torch.from_numpy(np.stack([image, mask]).astype(np.float32)),
            "dice": torch.tensor(dice(mask, gt160), dtype=torch.float32),
            "organ": torch.tensor(r["organ_idx"], dtype=torch.long),
        }
