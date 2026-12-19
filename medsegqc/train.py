"""Train MedSegQCNet on a MedSegQCZoo index.

    python -m medsegqc.train --config medsegqc/configs/ct_stage1.yaml
    python -m medsegqc.train --config medsegqc/configs/ct_stage2.yaml

Stage 1 trains on the synthetic index. Stage 2 trains on the harvested index,
starting from the stage-1 weights (``init_from``). Rows with split ``train`` are
trained on and rows with split ``val`` select the checkpoint (best val Spearman).
"""
from __future__ import annotations

import argparse
import math
import os
from typing import List

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader

from . import metrics
from .data import QCDataset, read_index
from .model import MedSegQCNet, load_weights


class QCModule(pl.LightningModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.cfg = cfg
        self.net = MedSegQCNet()
        self._pred: List[float] = []
        self._true: List[float] = []
        self._organ_hit: List[float] = []

    def _losses(self, batch):
        out = self.net(batch["x"])
        mse = F.mse_loss(out["dice"], batch["dice"])
        ce = F.cross_entropy(out["organ_logits"], batch["organ"])
        return out, mse, ce

    def training_step(self, batch, _):
        _, mse, ce = self._losses(batch)
        loss = mse + self.cfg["organ_loss_weight"] * ce
        bs = batch["x"].shape[0]
        self.log("train/dice_mse", mse, batch_size=bs, sync_dist=True)
        self.log("train/organ_ce", ce, batch_size=bs, sync_dist=True)
        self.log("train/loss", loss, prog_bar=True, batch_size=bs)
        return loss

    def validation_step(self, batch, _):
        out, mse, _ = self._losses(batch)
        self.log("val/loss", mse, prog_bar=True, batch_size=batch["x"].shape[0], sync_dist=True)
        self._pred += out["dice"].float().cpu().tolist()
        self._true += batch["dice"].cpu().tolist()
        self._organ_hit += (out["organ_logits"].argmax(-1) == batch["organ"]).float().cpu().tolist()

    def on_validation_epoch_end(self):
        local = (self._pred, self._true, self._organ_hit)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            parts = [None] * dist.get_world_size()
            dist.all_gather_object(parts, local)
        else:
            parts = [local]
        pred = np.concatenate([np.asarray(p[0], dtype=np.float64) for p in parts])
        true = np.concatenate([np.asarray(p[1], dtype=np.float64) for p in parts])
        hit = np.concatenate([np.asarray(p[2], dtype=np.float64) for p in parts])
        self._pred, self._true, self._organ_hit = [], [], []
        if pred.size == 0:
            return
        self.log("val/spearman", metrics.spearman(pred, true), prog_bar=True)
        self.log("val/pearson", metrics.pearson(pred, true))
        self.log("val/mae", metrics.mae(pred, true))
        self.log("val/organ_acc", float(hit.mean()), prog_bar=True)

    def configure_optimizers(self):
        c = self.cfg
        epochs, warmup = c["epochs"], c["warmup_epochs"]
        if c["optimizer"] == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        else:
            opt = torch.optim.AdamW(self.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        if warmup == 0:
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        else:
            def lr_lambda(epoch):
                if epoch < warmup:
                    return (epoch + 1) / warmup
                return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="Lightning checkpoint to resume from")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    pl.seed_everything(cfg["seed"], workers=True)
    train_ds = QCDataset(read_index(cfg["zoo_csv"], "train"), augment=True, seed=cfg["seed"])
    val_ds = QCDataset(read_index(cfg["zoo_csv"], "val"), augment=False, seed=cfg["seed"])
    print(f"train {len(train_ds)} rows | val {len(val_ds)} rows")
    nw = cfg["num_workers"]
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=nw,
                          pin_memory=True, persistent_workers=nw > 0)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=max(2, nw // 2),
                        pin_memory=True, persistent_workers=nw > 0)

    model = QCModule(cfg)
    if cfg.get("init_from"):
        missing, unexpected = load_weights(model.net, cfg["init_from"], strict=False)
        print(f"init from {cfg['init_from']} (missing {len(missing)}, unexpected {len(unexpected)})")

    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    gpus = cfg["gpus"]
    trainer = pl.Trainer(
        max_epochs=cfg["epochs"],
        accelerator="gpu",
        devices=gpus,
        strategy=DDPStrategy(process_group_backend="gloo") if len(gpus) > 1 else "auto",
        precision="16-mixed",
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        logger=[TensorBoardLogger(out_dir, name="tb", version=""), CSVLogger(out_dir, name="csv", version="")],
        callbacks=[
            ModelCheckpoint(dirpath=os.path.join(out_dir, "checkpoints"), filename="best-{epoch:02d}",
                            monitor="val/spearman", mode="max", save_top_k=cfg["save_top_k"],
                            save_last=cfg["save_last"]),
            EarlyStopping(monitor="val/spearman", mode="max", patience=cfg["patience"]),
            LearningRateMonitor(),
        ],
    )
    trainer.fit(model, train_dl, val_dl, ckpt_path=args.resume)
    best = trainer.checkpoint_callback.best_model_path
    if trainer.is_global_zero and best:
        export_weights(best, os.path.join(out_dir, "best.pth"))
        print(f"best checkpoint: {best} -> {out_dir}/best.pth")


def export_weights(ckpt_path: str, pth_path: str):
    """Save the network weights of a Lightning checkpoint as a plain state dict."""
    net = MedSegQCNet()
    load_weights(net, ckpt_path)
    torch.save(net.state_dict(), pth_path)


if __name__ == "__main__":
    main()
