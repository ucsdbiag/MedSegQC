"""nnU-Net v2 for MedSegQCZoo: dataset conversion, training and in-process prediction."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to

from medsegqc.model import ORGANS

from .. import totalseg

TRAINER = "nnUNetTrainerFreqSave"
CHANNEL_NAME = {"ct": "CT", "mri": "MRI"}


def dataset_name(cfg: dict) -> str:
    return f"Dataset{cfg['model']['dataset_id']:03d}_{cfg['model']['dataset_name']}"


def fold_dir(cfg: dict) -> Path:
    """``fold_<k>`` directory holding the checkpoints of a trained nnU-Net."""
    m = cfg["model"]
    return (Path(cfg["paths"]["nnunet_results"]) / dataset_name(cfg)
            / f"{TRAINER}__nnUNetPlans__{m.get('configuration', '3d_fullres')}" / f"fold_{m.get('fold', 0)}")


def set_env(cfg: dict):
    """nnU-Net reads its folders from the environment when ``nnunetv2.paths`` is first imported."""
    for key in ("nnunet_raw", "nnunet_preprocessed", "nnunet_results"):
        os.environ["nnUNet_" + key.split("_")[1]] = str(Path(cfg["paths"][key]).resolve())


def register_trainer():
    """Copy ``nnunet_trainer.py`` into nnU-Net's trainer package unless nnU-Net already finds the class."""
    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
    pkg = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer"
    found = recursive_find_python_class(str(pkg), TRAINER, "nnunetv2.training.nnUNetTrainer")
    if found is None:
        shutil.copy2(Path(__file__).with_name("nnunet_trainer.py"), pkg / "variants" / "medsegqc_trainer.py")
    elif not found.__module__.endswith("medsegqc_trainer"):
        print(f"[nnunet] using the existing {TRAINER} from {found.__module__}", flush=True)


def orthonormal_affine(aff: np.ndarray) -> np.ndarray:
    """Replace the direction cosines by the nearest orthonormal matrix, keeping the voxel sizes.

    Some TotalSegmentator-MRI headers are slightly non-orthonormal; SimpleITK (inside nnU-Net)
    rejects them while nibabel does not. A no-op on clean headers.
    """
    aff = np.asarray(aff, dtype=np.float64).copy()
    vox = np.linalg.norm(aff[:3, :3], axis=0)
    vox = np.where(vox == 0, 1.0, vox)
    u, _, vt = np.linalg.svd(aff[:3, :3] / vox)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    aff[:3, :3] = rot * vox
    return aff


def prepare_dataset(root: str, modality: str, raw_dir: str, name: str):
    """Write ``<raw_dir>/<name>`` in nnU-Net raw format; test subjects go to ``imagesTs``."""
    out = Path(raw_dir) / name
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    splits = totalseg.subject_splits(root, modality)
    n = 0
    for sid in sorted(d for d in os.listdir(root) if d.startswith("s")):
        img_p = totalseg.image_path(root, sid, modality)
        if not os.path.exists(img_p):
            continue
        tag = "Ts" if splits.get(sid, "train") == "test" else "Tr"
        img_dst = out / f"images{tag}" / f"{sid}_0000.nii.gz"
        lbl_dst = out / f"labels{tag}" / f"{sid}.nii.gz"
        if img_dst.exists() and lbl_dst.exists():
            n += 1
            continue
        ref = nib.load(img_p)
        label = np.zeros(ref.shape, dtype=np.uint8)
        for idx, organ in enumerate(ORGANS, start=1):
            p = totalseg.gt_path(root, sid, organ)
            if os.path.exists(p):
                label[nib.load(p).get_fdata() > 0.5] = idx
        if not label.any():
            continue
        aff = orthonormal_affine(ref.affine)
        nib.save(nib.Nifti1Image(np.asanyarray(ref.dataobj), aff), img_dst)
        nib.save(nib.Nifti1Image(label, aff), lbl_dst)
        n += 1
        if n % 100 == 0:
            print(f"converted {n} subjects", flush=True)
    labels = {"background": 0, **{o: i for i, o in enumerate(ORGANS, start=1)}}
    with open(out / "dataset.json", "w") as f:
        json.dump({"channel_names": {"0": CHANNEL_NAME[modality]}, "labels": labels,
                   "numTraining": len(os.listdir(out / "imagesTr")), "file_ending": ".nii.gz"}, f, indent=2)
    print(f"nnU-Net raw dataset: {n} subjects -> {out}")


def train_nnunet(cfg: dict):
    """Convert (once), plan + preprocess (once) and train fold ``model.fold`` with ``nnUNetTrainerFreqSave``."""
    name, m, t = dataset_name(cfg), cfg["model"], cfg["training"]
    for key in ("nnunet_raw", "nnunet_preprocessed", "nnunet_results"):
        os.makedirs(cfg["paths"][key], exist_ok=True)
    set_env(cfg)
    if not (Path(cfg["paths"]["nnunet_raw"]) / name / "dataset.json").exists():
        prepare_dataset(cfg["data"]["dataset_root"], cfg["data"]["modality"], cfg["paths"]["nnunet_raw"], name)
    if not (Path(cfg["paths"]["nnunet_preprocessed"]) / name / "nnUNetPlans.json").exists():
        subprocess.run(["nnUNetv2_plan_and_preprocess", "-d", str(m["dataset_id"]),
                        "--verify_dataset_integrity", "-c", "3d_fullres"], check=True)
    register_trainer()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(t["gpus"])
    os.environ["MEDSEGQC_NNUNET_CKPT_EPOCHS"] = ",".join(str(e) for e in t["checkpoint_epochs"])

    from nnunetv2.run.run_training import run_training
    run_training(dataset_name_or_id=str(m["dataset_id"]), configuration=m.get("configuration", "3d_fullres"),
                 fold=m.get("fold", 0), trainer_class_name=TRAINER, plans_identifier="nnUNetPlans",
                 export_validation_probabilities=True, num_gpus=len(str(t["gpus"]).split(",")))


def to_image_grid(pred: nib.Nifti1Image, image_path: str) -> np.ndarray:
    """Integer labels of ``pred`` on the voxel grid of ``image_path`` (nearest resampling if needed)."""
    ref = nib.load(image_path)
    arr = np.asarray(pred.get_fdata())
    if arr.shape != ref.shape:
        arr = resample_from_to(pred, ref, order=0).get_fdata()
    return arr.astype(np.int64)


class NnunetPredictor:
    """One nnU-Net fold in this process; ``load(checkpoint)`` swaps weights between calls."""

    def __init__(self, cfg: dict, device: torch.device):
        set_env(cfg)
        register_trainer()
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        self.model_dir = str(fold_dir(cfg).parent)
        self.fold = cfg["model"].get("fold", 0)
        self.predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                         perform_everything_on_device=device.type == "cuda", device=device,
                                         verbose=False, verbose_preprocessing=False, allow_tqdm=False)

    def load(self, checkpoint: Path):
        self.predictor.initialize_from_trained_model_folder(self.model_dir, use_folds=(self.fold,),
                                                            checkpoint_name=Path(checkpoint).name)

    def __call__(self, image_path: str, subject: str) -> Optional[np.ndarray]:
        """Label volume on the grid of ``image_path``, or ``None`` if nnU-Net fails on this image."""
        tmp_in, tmp_out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        try:
            os.symlink(Path(image_path).resolve(), tmp_in / f"{subject}_0000.nii.gz")
            self.predictor.predict_from_files_sequential([[str(tmp_in / f"{subject}_0000.nii.gz")]],
                                                         str(tmp_out), save_probabilities=False, overwrite=True,
                                                         folder_with_segs_from_prev_stage=None)
            outs = [tmp_out / f"{subject}.nii.gz"] if (tmp_out / f"{subject}.nii.gz").is_file() \
                else sorted(tmp_out.glob("*.nii.gz"))
            if not outs:
                return None
            return to_image_grid(nib.load(str(outs[0])), image_path)
        except Exception as e:  # e.g. SimpleITK rejecting a non-orthonormal NIfTI header
            print(f"[nnunet] {subject}: {e}", flush=True)
            return None
        finally:
            shutil.rmtree(tmp_in, ignore_errors=True)
            shutil.rmtree(tmp_out, ignore_errors=True)
