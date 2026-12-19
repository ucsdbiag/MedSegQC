"""MONAI data pipeline shared by segmenter training and harvest inference."""
from __future__ import annotations

import os
from typing import List

import nibabel as nib
import numpy as np
import torch
from monai import transforms as T
from monai.data import MetaTensor

from medsegqc.model import ORGANS

from .. import totalseg


def intensity_transform(recipe: str):
    """``ct``: HU clip [-1024, 1024] to [0, 1]. ``mri_clip01``: percentile clip (0.5, 99.5) to [0, 1]."""
    if recipe == "ct":
        return T.ScaleIntensityRanged(keys=["image"], a_min=-1024, a_max=1024, b_min=0, b_max=1, clip=True)
    if recipe == "mri_clip01":
        return T.ScaleIntensityRangePercentilesd(keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0,
                                                 clip=True)
    raise ValueError(f"unknown intensity recipe {recipe!r}")


class CombineOrganLabels(T.Transform):
    """Merge the per-organ masks into one label volume (organ ``i`` of ``ORGANS`` gets label ``i + 1``)."""

    def __call__(self, data):
        ref = data["image"]
        shape = ref.shape[1:]
        label = np.zeros(shape, dtype=np.float32)
        for idx, path in enumerate(data["organ_paths"], start=1):
            if path is None or not os.path.exists(path):
                continue
            mask = nib.load(path).get_fdata()
            if mask.shape != shape:
                continue
            label[mask > 0.5] = idx
        t = torch.from_numpy(label).unsqueeze(0)
        if isinstance(ref, MetaTensor):
            t = MetaTensor(t, affine=ref.affine.clone(), meta=dict(ref.meta))
        data["label"] = t
        return data


def data_dict(root: str, modality: str, subject: str) -> dict:
    paths = [totalseg.gt_path(root, subject, o) for o in ORGANS]
    return {
        "image": totalseg.image_path(root, subject, modality),
        "organ_paths": [p if os.path.isfile(p) else None for p in paths],
        "subject_id": subject,
    }


def data_dicts(root: str, modality: str, split: str, min_organs: int = 4) -> List[dict]:
    subs = totalseg.subjects_in_split(root, modality, split, ORGANS, min_organs)
    print(f"[{split}] {len(subs)} subjects")
    return [data_dict(root, modality, s) for s in subs]


def transforms(cfg: dict, mode: str) -> T.Compose:
    """Load, RAS-orient, resample to ``spacing``, normalise and crop to the body, then

    - ``train``: random patches with flips / rot90 / intensity jitter,
    - ``val``: one centre patch,
    - ``infer``: the whole volume, padded to at least one patch (sliding-window input).
    """
    d = cfg["data"]
    patch = list(d["patch_size"])
    spacing = tuple(d.get("spacing", [1.5, 1.5, 1.5]))
    chain = [
        T.LoadImaged(keys=["image"], image_only=True),
        T.EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
        CombineOrganLabels(),
        T.Orientationd(keys=["image", "label"], axcodes="RAS"),
        T.Spacingd(keys=["image", "label"], pixdim=spacing, mode=("bilinear", "nearest")),
        intensity_transform(d["intensity"]),
        T.CropForegroundd(keys=["image", "label"], source_key="image", margin=10),
    ]
    keys = ["image", "label"]
    if mode == "infer":
        return T.Compose(chain + [T.SpatialPadd(keys=keys, spatial_size=patch)])
    if mode == "val":
        return T.Compose(chain + [
            T.CenterSpatialCropd(keys=keys, roi_size=patch),
            T.SpatialPadd(keys=keys, spatial_size=patch),
        ])

    sampler = d.get("sampler", "posneg")
    if sampler == "classes":
        ratios = d.get("class_ratios") or [3] + [1] * len(ORGANS)
        assert len(ratios) == len(ORGANS) + 1
        crop = T.RandCropByLabelClassesd(keys=keys, label_key="label", spatial_size=patch,
                                         num_classes=len(ORGANS) + 1, ratios=ratios, num_samples=4)
    elif sampler == "posneg":
        crop = T.RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=patch,
                                        pos=1, neg=1, num_samples=4)
    else:
        raise ValueError(f"unknown sampler {sampler!r}")
    aug = [T.RandFlipd(keys=keys, prob=0.5, spatial_axis=a) for a in (0, 1, 2)]
    # rot90 in-plane would change the patch shape (and break collation) for anisotropic patches.
    if patch[0] == patch[1]:
        aug.append(T.RandRotate90d(keys=keys, prob=0.3, spatial_axes=(0, 1)))
    aug += [
        T.RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
        T.RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
    ]
    return T.Compose(chain + [T.SpatialPadd(keys=keys, spatial_size=patch), crop] + aug)
