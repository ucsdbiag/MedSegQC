"""Train one MedSegQCZoo segmenter and keep the checkpoints that the harvest reads.

    python -m medsegqczoo.segmenters.train --config medsegqczoo/configs/ct/swinunetr.yaml
    python -m medsegqczoo.segmenters.train --config medsegqczoo/configs/ct/nnunet.yaml

SwinUNETR, ResNet-UNet and UNet train with MONAI + Lightning and save
``checkpoint_epochNNNN.ckpt`` at ``training.checkpoint_epochs``, ``best_model.ckpt``
(best validation Dice) and ``last.ckpt``. ``model.name: nnunet`` converts the dataset,
plans, preprocesses and trains nnU-Net v2 (see ``medsegqczoo.segmenters.nnunet``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import yaml
from monai import transforms as T
from monai.data import CacheDataset, DataLoader, decollate_batch, list_data_collate
from monai.losses import DiceCELoss, GeneralizedDiceLoss
from monai.metrics import DiceMetric
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

from medsegqc.model import ORGANS

from .data import data_dicts, transforms
from .nets import NUM_CLASSES, build_net


class TotalSegDataModule(pl.LightningDataModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage=None):
        d = self.cfg["data"]
        root, modality = d["dataset_root"], d["modality"]
        self.train_ds = CacheDataset(data_dicts(root, modality, "train"), transforms(self.cfg, "train"),
                                     cache_rate=d.get("cache_rate", 0.1), num_workers=d.get("num_workers", 4))
        self.val_ds = CacheDataset(data_dicts(root, modality, "val"), transforms(self.cfg, "val"),
                                   cache_rate=1.0, num_workers=d.get("num_workers", 4))

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.cfg["training"]["batch_size"], shuffle=True,
                          num_workers=4, pin_memory=True, collate_fn=list_data_collate, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)


class SegLitModule(pl.LightningModule):
    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.cfg = cfg
        self.model = build_net(cfg)
        loss = cfg["training"].get("loss", "dicece")
        if loss == "dicece":
            self.loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
        elif loss == "gendice":
            self.loss_fn = GeneralizedDiceLoss(to_onehot_y=True, softmax=True)
        else:
            raise ValueError(f"unknown loss {loss!r}")
        self.dice_metric = DiceMetric(include_background=False, reduction="mean_batch")
        self.post_pred = T.AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)
        self.post_label = T.AsDiscrete(to_onehot=NUM_CLASSES)

    def training_step(self, batch, batch_idx):
        loss = self.loss_fn(self.model(batch["image"]), batch["label"].long())
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True,
                 batch_size=batch["image"].shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        labels = batch["label"].long()
        out = self.model(batch["image"])
        self.log("val/loss", self.loss_fn(out, labels), prog_bar=True, sync_dist=True, batch_size=1)
        self.dice_metric(y_pred=[self.post_pred(o) for o in decollate_batch(out)],
                         y=[self.post_label(l) for l in decollate_batch(labels)])

    def on_validation_epoch_end(self):
        per_organ = self.dice_metric.aggregate().cpu().numpy()
        self.dice_metric.reset()
        mean = float(np.nanmean(per_organ))
        self.log("val/dice_mean", mean, prog_bar=True, sync_dist=True)
        for organ, d in zip(ORGANS, per_organ):
            self.log(f"val/dice_{organ}", float(d), sync_dist=True)
        print(f"\n[epoch {self.current_epoch + 1}] val Dice {mean:.4f}  "
              + " ".join(f"{o}={d:.3f}" for o, d in zip(ORGANS, per_organ)))

    def configure_optimizers(self):
        t = self.cfg["training"]
        opt = torch.optim.AdamW(self.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
        return [opt], [{"scheduler": sched, "interval": "epoch"}]


class CheckpointAtEpochs(Callback):
    """Save ``checkpoint_epochNNNN.ckpt`` at the listed (1-based) epochs."""

    def __init__(self, save_dir: str, epochs):
        self.dir = Path(save_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.epochs = set(epochs)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch in self.epochs:
            trainer.save_checkpoint(str(self.dir / f"checkpoint_epoch{epoch:04d}.ckpt"))


def train_monai(cfg: dict, resume: str = None):
    t, paths, name = cfg["training"], cfg["paths"], cfg["model"]["name"]
    pl.seed_everything(t["seed"], workers=True)
    trainer = pl.Trainer(
        max_epochs=t["epochs"],
        accelerator="gpu",
        devices=t["gpus"],
        strategy=t.get("strategy", "auto"),
        callbacks=[
            CheckpointAtEpochs(paths["checkpoint_dir"], t["checkpoint_epochs"]),
            ModelCheckpoint(dirpath=paths["checkpoint_dir"], filename="best_model", monitor="val/dice_mean",
                            mode="max", save_top_k=1, save_last=True),
            LearningRateMonitor(logging_interval="epoch"),
        ],
        logger=[TensorBoardLogger(paths["log_dir"], name=name, version="run"),
                CSVLogger(paths["log_dir"], name=f"{name}_csv", version="run")],
        check_val_every_n_epoch=t.get("val_interval", 10),
        log_every_n_steps=10,
        precision="16-mixed",
        deterministic=False,
        gradient_clip_val=1.0,
    )
    trainer.fit(SegLitModule(cfg), datamodule=TotalSegDataModule(cfg), ckpt_path=resume)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="segmenter YAML (medsegqczoo/configs/{ct,mri}/*.yaml)")
    ap.add_argument("--resume", default=None, help="Lightning .ckpt to resume from (e.g. last.ckpt)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    torch.set_float32_matmul_precision("high")
    if cfg["model"]["name"] == "nnunet":
        from .nnunet import train_nnunet
        train_nnunet(cfg)
    else:
        train_monai(cfg, args.resume)


if __name__ == "__main__":
    main()
