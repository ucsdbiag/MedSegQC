"""On-disk format of MedSegQCZoo: 160^3 uint8 masks in HDF5 shards plus one CSV index.

Each CSV row points at one mask (``pred_h5_path``, ``pred_h5_index``) and at the
image and ground-truth NIfTI it was made from. ``medsegqc.data`` reads this format.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np

FIELDNAMES = [
    "split",
    "subject_id",
    "organ",
    "organ_idx",
    "source_architecture",
    "checkpoint_epoch",
    "checkpoint_path",
    "dice_true",
    "pred_h5_path",
    "pred_h5_index",
    "image_path",
    "gt_path",
]


class MaskShardWriter:
    """Appends 160^3 masks to ``<dir>/shard_00000.h5``, ``shard_00001.h5``, ..."""

    def __init__(self, shard_dir: Path, rows_per_shard: int = 2048, compression_level: int = 4):
        self.dir = Path(shard_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows_per_shard = rows_per_shard
        self.compression_level = compression_level
        self.f = None
        self.idx = -1
        self.n = 0
        self._next_shard()

    def _next_shard(self):
        if self.f is not None:
            self.f.close()
        self.idx += 1
        self.path = (self.dir / f"shard_{self.idx:05d}.h5").resolve()
        self.f = h5py.File(self.path, "w")
        gz = {"compression": "gzip", "compression_opts": self.compression_level}
        self.f.create_dataset("pred_160", (0, 160, 160, 160), np.uint8,
                              maxshape=(None, 160, 160, 160), chunks=(1, 160, 160, 160), **gz)
        self.f.create_dataset("subject_id", (0,), h5py.string_dtype("utf-8"), maxshape=(None,), chunks=(256,))
        self.f.create_dataset("organ_idx", (0,), np.int16, maxshape=(None,), chunks=(1024,))
        self.f.create_dataset("checkpoint_epoch", (0,), np.int32, maxshape=(None,), chunks=(1024,))
        self.f.create_dataset("split", (0,), "S8", maxshape=(None,), chunks=(1024,))
        self.f.create_dataset("dice_true", (0,), np.float32, maxshape=(None,), chunks=(1024,))
        self.n = 0

    def append(self, mask: np.ndarray, subject_id: str, organ_idx: int, epoch: int,
               split: str, dice: float) -> Tuple[str, int]:
        """Write one mask; returns (shard path, row index in that shard)."""
        assert mask.shape == (160, 160, 160)
        if self.n >= self.rows_per_shard:
            self._next_shard()
        i = self.n
        values = {
            "pred_160": mask.astype(np.uint8),
            "subject_id": subject_id,
            "organ_idx": organ_idx,
            "checkpoint_epoch": epoch,
            "split": split.encode("utf-8")[:8].ljust(8),
            "dice_true": dice,
        }
        for name, v in values.items():
            ds = self.f[name]
            ds.resize(i + 1, axis=0)
            ds[i] = v
        self.n += 1
        self.f.flush()
        return str(self.path), i

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_index(path: Path):
    """Open a CSV index for appending; writes the header if the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or os.path.getsize(path) == 0
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
    if new:
        w.writeheader()
    return f, w
