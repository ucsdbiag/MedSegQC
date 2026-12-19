"""MedSegQCNet: 3D ResNet-18 over [image, mask] with a Dice head and an organ head."""
from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import resnet18

ORGANS = [
    "liver",
    "spleen",
    "kidney_left",
    "kidney_right",
    "pancreas",
    "stomach",
    "aorta",
    "adrenal_gland_left",
    "adrenal_gland_right",
    "prostate",
    "urinary_bladder",
    "gallbladder",
]


class MedSegQCNet(nn.Module):
    def __init__(self, in_channels: int = 2, num_organs: int = len(ORGANS)):
        super().__init__()
        self.backbone = resnet18(
            spatial_dims=3,
            n_input_channels=in_channels,
            num_classes=512,
            feed_forward=True,
            pretrained=False,
        )
        self.fc_dice = nn.Linear(512, 1)
        self.fc_organ = nn.Linear(512, num_organs)

    def forward(self, x: torch.Tensor) -> dict:
        h = self.backbone(x)
        return {
            "dice": torch.sigmoid(self.fc_dice(h)).squeeze(-1),
            "organ_logits": self.fc_organ(h),
        }


def load_weights(net: nn.Module, path: str, strict: bool = True):
    """Load a ``.pth`` state dict, or the ``net.*`` weights of a Lightning ``.ckpt``."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("state_dict", blob)
    if any(k.startswith("net.") for k in state):
        state = {k[4:]: v for k, v in state.items() if k.startswith("net.")}
    return net.load_state_dict(state, strict=strict)
