"""Generate the synthetic part of MedSegQCZoo: corrupted ground-truth masks.

    python -m medsegqczoo.synthetic --modality ct \
        --dataset_root /path/to/Totalsegmentator_dataset_v201 \
        --out_dir zoo_ct --num_masks 5015

Writes ``<out_dir>/h5/synthetic/<split>/shard_*.h5`` and ``<out_dir>/index/synthetic.csv``
in the same format as ``medsegqczoo.harvest``. ``--num_masks`` sets the number of
training masks; validation gets one mask per (subject, organ) pair. ``--rows`` replays
a fixed row list instead, e.g. ``manifests/ct_synthetic.csv`` for the paper's data.
"""
from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import nibabel as nib
import numpy as np

from medsegqc.data import row_seed
from medsegqc.model import ORGANS
from medsegqc.preprocess import bbox_slices, crop_to_grid, dice

from . import totalseg
from .corruptions import corrupt, stratum
from .store import MaskShardWriter, open_index


def discover_pairs(root: str, modality: str, split: str) -> List[dict]:
    presence = totalseg.organ_presence(root, ORGANS)
    pairs = []
    for sid in totalseg.subjects_in_split(root, modality, split, ORGANS):
        for oi, organ in enumerate(ORGANS):
            if presence[sid][oi]:
                pairs.append({"split": split, "subject_id": sid, "organ_idx": oi, "organ": organ})
    return pairs


def expand(pairs: List[dict], n: int, seed: int) -> List[dict]:
    """``n`` masks over ``pairs``: a seeded subset if n < len(pairs), else repeated passes."""
    if n < len(pairs):
        keep = np.sort(np.random.default_rng(seed).choice(len(pairs), n, replace=False))
        return [dict(pairs[i], repeat=0) for i in keep]
    return [dict(pairs[k % len(pairs)], repeat=k // len(pairs)) for k in range(n)]


def make_mask(job):
    row, idx, root, modality, base_seed = job
    img_p = totalseg.image_path(root, row["subject_id"], modality)
    gt_p = totalseg.gt_path(root, row["subject_id"], row["organ"])
    image = nib.load(img_p).get_fdata().astype(np.float32)
    gt = (nib.load(gt_p).get_fdata() > 0.5).astype(np.float32)

    slc = bbox_slices(gt)
    rng = np.random.default_rng(row_seed(base_seed, idx, row["subject_id"], row["repeat"]))
    s = stratum(row["subject_id"], row["organ_idx"], row["organ"])
    bad = np.zeros_like(gt)
    bad[slc] = corrupt(gt[slc], rng, s)

    _, (gt160, bad160) = crop_to_grid(image, gt, [bad])
    return row, bad160, dice(bad160, gt160), img_p, gt_p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--modality", choices=["ct", "mri"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_masks", type=int, default=None, help="training masks (default: one per pair)")
    ap.add_argument("--rows", default=None, help="CSV with split,subject_id,organ_idx,organ[,repeat]")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    by_split: Dict[str, List[dict]] = {}
    if args.rows:
        with open(args.rows, newline="") as f:
            for r in csv.DictReader(f):
                r["organ_idx"] = int(r["organ_idx"])
                r["repeat"] = int(r.get("repeat") or 0)
                by_split.setdefault(r["split"], []).append(r)
    else:
        for split in args.splits:
            pairs = discover_pairs(args.dataset_root, args.modality, split)
            n = args.num_masks if (split == "train" and args.num_masks) else len(pairs)
            by_split[split] = expand(pairs, n, args.seed)

    out = Path(args.out_dir)
    index_f, index = open_index(out / "index" / "synthetic.csv")
    with Pool(args.workers) as pool:
        for split, rows in by_split.items():
            jobs = [(r, i, args.dataset_root, args.modality, args.seed) for i, r in enumerate(rows)]
            with MaskShardWriter(out / "h5" / "synthetic" / split) as writer:
                for k, (row, mask, d, img_p, gt_p) in enumerate(pool.imap(make_mask, jobs, chunksize=1)):
                    h5_path, h5_idx = writer.append(mask, row["subject_id"], row["organ_idx"], -1, split, d)
                    index.writerow({
                        "split": split, "subject_id": row["subject_id"], "organ": row["organ"],
                        "organ_idx": row["organ_idx"], "source_architecture": "synthetic",
                        "checkpoint_epoch": -1, "checkpoint_path": "", "dice_true": f"{d:.8f}",
                        "pred_h5_path": h5_path, "pred_h5_index": h5_idx,
                        "image_path": img_p, "gt_path": gt_p,
                    })
                    if (k + 1) % 100 == 0 or k + 1 == len(rows):
                        print(f"{split}: {k + 1}/{len(rows)}", flush=True)
    index_f.close()


if __name__ == "__main__":
    main()
