"""Predict the Dice of one segmentation mask without a reference.

    python -m medsegqc.infer --image ct.nii.gz --mask liver_pred.nii.gz --modality ct

Both volumes are first brought into the frame of the training data (``load_pair``).
The box around the mask (8-voxel margin) is then resized to 160^3, the image is
z-scored, and the network returns the predicted Dice and the organ the mask shows.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to, resample_to_output

from .model import ORGANS, MedSegQCNet, load_weights
from .preprocess import crop_to_grid, zscore

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


def load_pair(image_path: str, mask_path: str, modality: str):
    """Image and mask in the frame of the training data.

    The mask is resampled onto the image grid if needed, both are reoriented to RAS,
    and CT is resampled to 1.5 mm isotropic (TotalSegmentator CT). MRI keeps its
    spacing, since TotalSegmentator MRI has no common one. Mask values are kept, so
    one organ of a label map can be selected afterwards (``mask == label``).
    ``.npz`` inputs are used as given.
    """
    if image_path.endswith(".npz"):
        image, mask = (np.load(p) for p in (image_path, mask_path))
        return image[image.files[0]].astype(np.float32), mask[mask.files[0]].astype(np.float32)
    img, msk = nib.load(image_path), nib.load(mask_path)
    if msk.shape[:3] != img.shape[:3] or not np.allclose(msk.affine, img.affine, atol=1e-3):
        msk = resample_from_to(msk, (img.shape[:3], img.affine), order=0)
    img, msk = nib.as_closest_canonical(img), nib.as_closest_canonical(msk)
    if modality == "ct":
        img = resample_to_output(img, voxel_sizes=1.5, order=1)
        msk = resample_from_to(msk, img, order=0)
    return img.get_fdata().astype(np.float32), msk.get_fdata().astype(np.float32)


def preprocess(image: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    image, (mask,) = crop_to_grid(image, (mask > 0.5).astype(np.float32))
    return torch.from_numpy(np.stack([zscore(image), mask]))[None]


def load_model(modality: str = "ct", weights: str = None, device: str = "cpu") -> MedSegQCNet:
    net = MedSegQCNet()
    load_weights(net, weights or str(CHECKPOINTS / f"medsegqc_{modality}.pth"))
    return net.eval().to(device)


@torch.no_grad()
def predict(net: MedSegQCNet, image: np.ndarray, mask: np.ndarray) -> dict:
    """Predicted Dice of a single-organ binary mask."""
    values = np.unique(mask[mask > 0])
    if len(values) == 0:
        raise ValueError("mask is empty")
    if len(values) > 1:
        raise ValueError("mask holds several labels; pass one organ, e.g. mask == label")
    device = next(net.parameters()).device
    out = net(preprocess(image, mask).to(device))
    organ = int(out["organ_logits"].argmax(-1))
    return {"dice": float(out["dice"]), "organ": ORGANS[organ]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help=".nii/.nii.gz or .npz")
    ap.add_argument("--mask", required=True, help="binary mask or label map")
    ap.add_argument("--label", type=int, nargs="+", default=None,
                    help="label values to score, one organ each (default: every label in the mask)")
    ap.add_argument("--modality", choices=["ct", "mri"], default="ct")
    ap.add_argument("--weights", default=None, help="default: checkpoints/medsegqc_<modality>.pth")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    net = load_model(args.modality, args.weights, args.device)
    image, mask = load_pair(args.image, args.mask, args.modality)
    labels = args.label or [int(v) for v in np.unique(mask) if v > 0]
    if not labels:
        raise SystemExit("mask is empty")
    for label in labels:
        if not (mask == label).any():
            print(f"label {label}: not in mask")
            continue
        result = predict(net, image, (mask == label).astype(np.float32))
        print(f"label {label}: predicted Dice {result['dice']:.4f}, predicted organ {result['organ']}")


if __name__ == "__main__":
    main()
