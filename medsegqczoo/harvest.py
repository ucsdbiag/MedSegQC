"""Harvest the real-segmenter part of MedSegQCZoo: predictions of every saved checkpoint.

    python -m medsegqczoo.harvest --config medsegqczoo/configs/ct/harvest.yaml

For each architecture and checkpoint (``checkpoint_epochNNNN``, plus best = -1 and
nnU-Net final = -2) every subject of the requested splits is segmented, the label
volume is brought back to the native image grid, and each organ with a non-empty
ground truth is cropped to the 160^3 grid (``medsegqc.preprocess.crop_to_grid``).

Writes ``<out_dir>/h5/<arch>/<split>/rank<r>/shard_*.h5`` and ``<out_dir>/index/error_zoo.csv``
(merged from ``error_zoo_part<r>.csv``). Work is split over ``world_size`` processes on
``num_gpus`` GPUs by hashing (arch, epoch, subject). A rerun with the same ``world_size``
skips rows already in its part CSV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import yaml
from nibabel.processing import resample_from_to

from medsegqc.model import ORGANS
from medsegqc.preprocess import crop_to_grid, dice

from . import totalseg
from .store import FIELDNAMES, MaskShardWriter, open_index

Checkpoint = Tuple[int, Path]


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def find_checkpoints(arch: str, seg_cfg: dict, include_best: bool, include_final: bool) -> List[Checkpoint]:
    """Sorted ``(epoch, path)``; best is epoch -1, nnU-Net's ``checkpoint_final.pth`` is -2."""
    if arch == "nnunet":
        from .segmenters.nnunet import fold_dir
        d, ext, best = fold_dir(seg_cfg), "pth", "checkpoint_best.pth"
    else:
        d, ext, best = Path(seg_cfg["paths"]["checkpoint_dir"]), "ckpt", "best_model.ckpt"
    out = sorted((int(re.search(r"epoch(\d+)", p.name).group(1)), p) for p in d.glob(f"checkpoint_epoch*.{ext}"))
    if include_best and (d / best).is_file():
        out.append((-1, d / best))
    if arch == "nnunet" and include_final and (d / "checkpoint_final.pth").is_file():
        out.append((-2, d / "checkpoint_final.pth"))
    return out


def lightning_predictor(seg_cfg: dict, ckpt: Path, device: torch.device, root: str, modality: str,
                        overlap: float, sw_batch_size: int) -> Callable[[str], Optional[np.ndarray]]:
    """``predict(subject)`` -> label volume on the native image grid, for a SegLitModule checkpoint."""
    from monai.inferers import sliding_window_inference

    from .segmenters.data import data_dict, transforms
    from .segmenters.nets import build_net, load_lightning_weights

    net = load_lightning_weights(build_net(seg_cfg), str(ckpt)).to(device).eval()
    tfm = transforms(seg_cfg, "infer")
    roi = tuple(seg_cfg["data"]["patch_size"])

    def predict(subject: str) -> np.ndarray:
        img = tfm(data_dict(root, modality, subject))["image"]
        affine = np.asarray(img.affine.detach().cpu(), dtype=np.float64)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = sliding_window_inference(img.unsqueeze(0).to(device), roi_size=roi,
                                              sw_batch_size=sw_batch_size, predictor=net,
                                              overlap=overlap, mode="gaussian")
        pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.int16)
        ref = nib.load(totalseg.image_path(root, subject, modality))
        try:
            return np.asarray(resample_from_to(nib.Nifti1Image(pred, affine), ref, order=0).get_fdata(),
                              dtype=np.int64)
        except Exception:
            if pred.shape == ref.shape:
                return pred.astype(np.int64)
            raise

    return predict


def organ_masks(root: str, modality: str, subject: str, labels: np.ndarray):
    """Yield ``(organ_idx, pred_160 uint8, dice_true)`` for each organ with a non-empty ground truth."""
    shape = nib.load(totalseg.image_path(root, subject, modality)).shape
    if labels.shape != shape:
        return
    for oi, organ in enumerate(ORGANS):
        p = totalseg.gt_path(root, subject, organ)
        if not os.path.isfile(p):
            continue
        gt = nib.load(p).get_fdata().astype(np.float32)
        if gt.shape != shape or not (gt > 0.5).any():
            continue
        gt = (gt > 0.5).astype(np.float32)
        # Only the masks are kept, so the ground truth stands in for the image.
        _, (gt160, pred160) = crop_to_grid(gt, gt, [(labels == oi + 1).astype(np.float32)])
        yield oi, pred160.astype(np.uint8), dice(pred160, gt160)


def shard_rank(arch: str, epoch: int, subject: str, world_size: int) -> int:
    return int(hashlib.md5(f"{arch}|{epoch}|{subject}".encode()).hexdigest()[:8], 16) % world_size


class ResumingShardWriter(MaskShardWriter):
    """Starts after the last existing shard instead of overwriting shards from an earlier run."""

    def _next_shard(self):
        while (self.dir / f"shard_{self.idx + 1:05d}.h5").exists():
            self.idx += 1
        super()._next_shard()


def read_done(part: Path):
    """Rows already in a part CSV; drops a trailing half-written line left by a crash."""
    done, per_subject = set(), Counter()
    if not part.exists():
        return done, per_subject
    with open(part, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)
    with open(part, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["source_architecture"], int(r["checkpoint_epoch"]), r["subject_id"])
            done.add(key + (int(r["organ_idx"]),))
            per_subject[key] += 1
    return done, per_subject


def run_rank(rank: int, cfg: dict):
    # The paper zoo was harvested with TF32 matmuls enabled.
    torch.set_float32_matmul_precision("high")
    root, modality, ws = cfg["dataset_root"], cfg["modality"], int(cfg["world_size"])
    n_gpu = min(int(cfg.get("num_gpus") or torch.cuda.device_count()), torch.cuda.device_count())
    device = torch.device(f"cuda:{rank % n_gpu}") if n_gpu > 0 else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    out = Path(cfg["out_dir"])
    presence = totalseg.organ_presence(root, ORGANS)
    subjects: Dict[str, List[str]] = {}
    for split in cfg["splits"]:
        subs = totalseg.subjects_in_split(root, modality, split, ORGANS, int(cfg.get("min_organs", 1)))
        if cfg.get("subjects"):
            subs = [s for s in subs if s in set(cfg["subjects"])]
        subjects[split] = subs[: cfg["max_subjects_per_split"]] if cfg.get("max_subjects_per_split") else subs

    part = out / "index" / f"error_zoo_part{rank}.csv"
    done, per_subject = read_done(part)
    index_f, index = open_index(part)
    writers: Dict[Tuple[str, str], MaskShardWriter] = {}
    nnunet = None
    try:
        for arch, spec in cfg["architectures"].items():
            seg_cfg = load_yaml(spec["config"])
            for epoch, ckpt in find_checkpoints(arch, seg_cfg, cfg.get("include_best", True),
                                                spec.get("include_final", False)):
                todo = [(split, s) for split, subs in subjects.items() for s in subs
                        if shard_rank(arch, epoch, s, ws) == rank
                        and per_subject[arch, epoch, s] < sum(presence.get(s, []))]
                if not todo:
                    continue
                if arch == "nnunet":
                    from .segmenters.nnunet import NnunetPredictor
                    nnunet = nnunet or NnunetPredictor(seg_cfg, device)
                    nnunet.load(ckpt)

                    def predict(s):
                        return nnunet(totalseg.image_path(root, s, modality), s)
                else:
                    predict = lightning_predictor(seg_cfg, ckpt, device, root, modality,
                                                  float(cfg.get("sliding_window_overlap", 0.5)),
                                                  int(cfg.get("sw_batch_size", 1)))
                for split, s in todo:
                    labels = predict(s)
                    if labels is None:
                        print(f"[rank{rank}] {arch} ep={epoch} {s}: prediction failed, skipped", flush=True)
                        continue
                    n = 0
                    for oi, mask, d in organ_masks(root, modality, s, labels):
                        if (arch, epoch, s, oi) in done:
                            continue
                        if (arch, split) not in writers:
                            writers[arch, split] = ResumingShardWriter(
                                out / "h5" / arch / split / f"rank{rank}", int(cfg.get("rows_per_shard", 2048)))
                        h5_path, h5_idx = writers[arch, split].append(mask, s, oi, epoch, split, d)
                        index.writerow({
                            "split": split, "subject_id": s, "organ": ORGANS[oi], "organ_idx": oi,
                            "source_architecture": arch, "checkpoint_epoch": epoch, "checkpoint_path": str(ckpt),
                            "dice_true": f"{d:.8f}", "pred_h5_path": h5_path, "pred_h5_index": h5_idx,
                            "image_path": totalseg.image_path(root, s, modality),
                            "gt_path": totalseg.gt_path(root, s, ORGANS[oi]),
                        })
                        index_f.flush()
                        n += 1
                    print(f"[rank{rank}] {arch} ep={epoch} {split} {s} organs={n}", flush=True)
                del predict
                torch.cuda.empty_cache()
    finally:
        for w in writers.values():
            w.close()
        index_f.close()


def merge_parts(out: Path):
    parts = sorted((out / "index").glob("error_zoo_part*.csv"), key=lambda p: int(re.search(r"\d+", p.stem).group()))
    with open(out / "index" / "error_zoo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        for p in parts:
            with open(p, newline="", encoding="utf-8") as fin:
                w.writerows(csv.DictReader(fin))
    print(f"merged {len(parts)} parts -> {out / 'index' / 'error_zoo.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="harvest YAML (medsegqczoo/configs/{ct,mri}/harvest.yaml)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--architectures", nargs="+", default=None, help="subset of the config's architectures")
    ap.add_argument("--world_size", type=int, default=None)
    ap.add_argument("--num_gpus", type=int, default=None, help="process r uses cuda:(r %% num_gpus)")
    ap.add_argument("--max_subjects_per_split", type=int, default=None)
    ap.add_argument("--subjects", nargs="+", default=None, help="only these subject ids")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    for key in ("out_dir", "world_size", "num_gpus", "max_subjects_per_split", "subjects"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.architectures:
        cfg["architectures"] = {a: cfg["architectures"][a] for a in args.architectures}
    out = Path(cfg["out_dir"])
    (out / "index").mkdir(parents=True, exist_ok=True)
    with open(out / "index" / "harvest_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    ws = int(cfg["world_size"])
    if ws > 1:
        import torch.multiprocessing as mp
        mp.spawn(run_rank, args=(cfg,), nprocs=ws, join=True)
    else:
        run_rank(0, cfg)
    merge_parts(out)


if __name__ == "__main__":
    main()
