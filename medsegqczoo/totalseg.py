"""TotalSegmentator CT / MRI layout: subject splits, organ presence and file paths.

Expected layout (as downloaded from Zenodo)::

    <root>/meta.csv
    <root>/s0000/ct.nii.gz            (mri.nii.gz for TotalSegmentator-MRI)
    <root>/s0000/segmentations/liver.nii.gz
"""
from __future__ import annotations

import csv
import json
import os
import random
from typing import Dict, List

import nibabel as nib

IMAGE_FILE = {"ct": "ct.nii.gz", "mri": "mri.nii.gz"}
# TotalSegmentator-MRI has no official val split, so 15% of train subjects become val.
VAL_FRACTION = {"ct": 0.0, "mri": 0.15}


def image_path(root: str, subject: str, modality: str) -> str:
    return os.path.join(root, subject, IMAGE_FILE[modality])


def gt_path(root: str, subject: str, organ: str) -> str:
    return os.path.join(root, subject, "segmentations", f"{organ}.nii.gz")


def subject_splits(root: str, modality: str, seed: int = 42) -> Dict[str, str]:
    """``{subject_id: 'train' | 'val' | 'test'}`` from ``meta.csv``."""
    splits = {}
    with open(os.path.join(root, "meta.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            splits[row["image_id"]] = row["split"]
    frac = VAL_FRACTION[modality]
    if frac > 0 and "val" not in splits.values():
        train = sorted(s for s, sp in splits.items() if sp == "train")
        random.Random(seed).shuffle(train)
        for s in train[: max(1, int(round(frac * len(train))))]:
            splits[s] = "val"
    return splits


def organ_presence(root: str, organs: List[str]) -> Dict[str, List[bool]]:
    """Per subject, whether each organ mask is non-empty. Cached in ``<root>/organ_presence.json``."""
    cache = os.path.join(root, "organ_presence.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    print("Building organ presence cache (one pass over all masks)...")
    out = {}
    for sid in sorted(d for d in os.listdir(root) if d.startswith("s")):
        pres = []
        for organ in organs:
            try:
                pres.append(bool(nib.load(gt_path(root, sid, organ)).get_fdata().max() > 0))
            except (FileNotFoundError, OSError):
                pres.append(False)
        out[sid] = pres
    with open(cache, "w") as f:
        json.dump(out, f)
    return out


def subjects_in_split(root: str, modality: str, split: str, organs: List[str], min_organs: int = 1) -> List[str]:
    """Sorted subjects of ``split`` that have an image and at least ``min_organs`` organs."""
    presence = organ_presence(root, organs)
    out = []
    for sid, sp in sorted(subject_splits(root, modality).items()):
        if sp != split or not os.path.isfile(image_path(root, sid, modality)):
            continue
        if sum(presence.get(sid, [])[: len(organs)]) >= min_organs:
            out.append(sid)
    return out
