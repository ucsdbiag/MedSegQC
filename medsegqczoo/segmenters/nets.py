"""The three MONAI-based segmenters of MedSegQCZoo (nnU-Net is configured by nnU-Net itself)."""
from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import UNet, SwinUNETR

from medsegqc.model import ORGANS

NUM_CLASSES = len(ORGANS) + 1


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.skip is None else self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ShallowResNetUNet(nn.Module):
    """Deliberately under-capacity 3D U-Net: ResNet encoder 32-64-128, transpose-conv decoder."""

    def __init__(self, in_channels: int = 1, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.enc0 = nn.Sequential(
            nn.Conv3d(in_channels, 32, 3, padding=1, bias=False),
            nn.InstanceNorm3d(32, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.enc1 = ResBlock3D(32, 64, stride=2)
        self.enc2 = ResBlock3D(64, 128, stride=2)
        self.bottleneck = ResBlock3D(128, 128, stride=2)
        self.up2 = nn.ConvTranspose3d(128, 128, 2, stride=2)
        self.dec2 = ResBlock3D(128 + 128, 128)
        self.up1 = nn.ConvTranspose3d(128, 64, 2, stride=2)
        self.dec1 = ResBlock3D(64 + 64, 64)
        self.up0 = nn.ConvTranspose3d(64, 32, 2, stride=2)
        self.dec0 = ResBlock3D(32 + 32, 32)
        self.head = nn.Conv3d(32, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)
        d2 = self.dec2(self._cat(self.up2(b), e2))
        d1 = self.dec1(self._cat(self.up1(d2), e1))
        d0 = self.dec0(self._cat(self.up0(d1), e0))
        return self.head(d0)

    @staticmethod
    def _cat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if up.shape[2:] != skip.shape[2:]:
            up = nn.functional.interpolate(up, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return torch.cat([up, skip], dim=1)


def build_net(cfg: dict) -> nn.Module:
    """Network named by ``cfg['model']['name']``; ``cfg`` is a segmenter config."""
    m = cfg["model"]
    if m["name"] == "swinunetr":
        return SwinUNETR(
            img_size=tuple(cfg["data"]["patch_size"]),
            in_channels=1,
            out_channels=NUM_CLASSES,
            feature_size=48,
            depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24),
            use_checkpoint=True,
        )
    if m["name"] == "resnet_unet":
        return ShallowResNetUNet(in_channels=1, num_classes=NUM_CLASSES)
    if m["name"] == "unet":
        return UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=NUM_CLASSES,
            channels=m.get("channels", (32, 64, 128, 256, 512)),
            strides=m.get("strides", (2, 2, 2, 2)),
            num_res_units=m.get("num_res_units", 2),
            dropout=m.get("dropout", 0.1),
        )
    raise ValueError(f"unknown model {m['name']!r}")


def load_lightning_weights(net: nn.Module, ckpt_path: str) -> nn.Module:
    """Load the ``model.*`` weights of a ``SegLitModule`` checkpoint into ``net``."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
    net.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}, strict=True)
    return net
