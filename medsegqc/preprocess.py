"""Cropping, resizing and Dice on the 160^3 grid that MedSegQC reads.

Every mask in MedSegQCZoo and every training sample goes through
``crop_to_grid``: the box around the reference mask (plus an 8-voxel margin)
is cut out of the image and the masks, then resized to 160^3.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SPATIAL_SIZE = (160, 160, 160)
BBOX_MARGIN = 8


def bbox_slices(mask: np.ndarray, margin: int = BBOX_MARGIN) -> Tuple[slice, slice, slice]:
    """Bounding box of ``mask > 0.5`` grown by ``margin`` voxels (whole volume if empty)."""
    m = mask > 0.5
    if not m.any():
        return slice(None), slice(None), slice(None)
    idx = np.where(m)
    return tuple(slice(max(0, i.min() - margin), i.max() + margin + 1) for i in idx)


def resize(vol: np.ndarray, size: Sequence[int], is_label: bool) -> np.ndarray:
    """Trilinear resize for images, nearest for masks."""
    t = torch.from_numpy(vol.astype(np.float32))[None, None]
    if is_label:
        out = F.interpolate(t, size=tuple(size), mode="nearest")
    else:
        out = F.interpolate(t, size=tuple(size), mode="trilinear", align_corners=False)
    return out[0, 0].numpy()


def crop_to_grid(
    image: np.ndarray,
    ref_mask: np.ndarray,
    masks: Sequence[np.ndarray] = (),
    margin: int = BBOX_MARGIN,
    size: Sequence[int] = SPATIAL_SIZE,
):
    """Crop ``image`` and ``masks`` to the box of ``ref_mask`` and resize them to ``size``.

    Returns the resized image (float32) and a list of resized binary masks; the
    first mask in that list is ``ref_mask`` itself.
    """
    slc = bbox_slices(ref_mask, margin)
    img = resize(image[slc].astype(np.float32), size, is_label=False)
    out = []
    for m in (ref_mask, *masks):
        crop = (m[slc] > 0.5).astype(np.float32)
        out.append((resize(crop, size, is_label=True) > 0.5).astype(np.float32))
    return img, out


def zscore(image: np.ndarray) -> np.ndarray:
    return (image - float(image.mean())) / (float(image.std()) + 1e-6)


def dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    """Dice of two binary volumes; 1.0 when both are empty."""
    p = pred.astype(np.float32).ravel()
    g = gt.astype(np.float32).ravel()
    sp, sg = float(p.sum()), float(g.sum())
    if sp <= 0 and sg <= 0:
        return 1.0
    return float((2.0 * float((p * g).sum()) + eps) / (sp + sg + eps))
