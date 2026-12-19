"""Evaluate a trained MedSegQC model on the test split of a MedSegQCZoo index.

    python -m medsegqc.evaluate --zoo_csv zoo_ct/index/error_zoo.csv \
        --weights checkpoints/medsegqc_ct.pth --out_dir eval_ct

Writes ``predictions.csv`` (one row per mask) and ``metrics.json`` (overall and per organ).
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import metrics
from .data import QCDataset, read_index
from .model import ORGANS, MedSegQCNet, load_weights


@torch.no_grad()
def predict_rows(net, rows, device, batch_size=8, num_workers=8):
    loader = DataLoader(QCDataset(rows), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    pred, organ_pred = [], []
    for batch in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = net(batch["x"].to(device))
        pred += out["dice"].float().cpu().tolist()
        organ_pred += out["organ_logits"].argmax(-1).cpu().tolist()
    return np.array(pred), np.array(organ_pred)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zoo_csv", required=True)
    ap.add_argument("--weights", required=True, help=".pth state dict or Lightning .ckpt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MedSegQCNet()
    load_weights(net, args.weights)
    net.eval().to(device)

    rows = read_index(args.zoo_csv, args.split)
    print(f"{len(rows)} {args.split} rows")
    pred, organ_pred = predict_rows(net, rows, device, args.batch_size, args.num_workers)
    # Scored against the Dice stored in the index; the smoothed Dice used as the
    # training target reorders the many near-empty masks and shifts Spearman.
    true = np.array([float(r["dice_true"]) for r in rows])
    organ = np.array([r["organ_idx"] for r in rows])

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "organ", "source_architecture", "checkpoint_epoch",
                    "dice_true", "dice_pred", "organ_pred"])
        for r, p, op in zip(rows, pred, organ_pred):
            w.writerow([r["subject_id"], r["organ"], r["source_architecture"], r["checkpoint_epoch"],
                        r["dice_true"], f"{p:.6f}", ORGANS[op]])

    result = {"overall": metrics.summary(pred, true), "organ_accuracy": float((organ_pred == organ).mean())}
    result["per_organ"] = {ORGANS[k]: metrics.summary(pred[organ == k], true[organ == k])
                           for k in np.unique(organ)}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    o = result["overall"]
    print("  ".join(f"{k} {v:.3f}" for k, v in o.items() if k != "n"))


if __name__ == "__main__":
    main()
