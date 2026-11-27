"""Keypoint heatmap network: ResNet backbone + deconvolution head
(the "Simple Baselines" design, Xiao et al. 2018). Output stride 4."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from .keypoints import NUM_KEYPOINTS

_BACKBONES = {
    "resnet18": (torchvision.models.resnet18, "IMAGENET1K_V1", 512),
    "resnet34": (torchvision.models.resnet34, "IMAGENET1K_V1", 512),
    "resnet50": (torchvision.models.resnet50, "IMAGENET1K_V2", 2048),
}


class KeypointNet(nn.Module):
    def __init__(self, backbone: str = "resnet34", pretrained: bool = True,
                 num_keypoints: int = NUM_KEYPOINTS, head_channels: int = 256):
        super().__init__()
        fn, weights, ch = _BACKBONES[backbone]
        net = fn(weights=weights if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])  # stride 32
        layers, c_in = [], ch
        for _ in range(3):  # 32 -> 4
            layers += [nn.ConvTranspose2d(c_in, head_channels, 4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(head_channels), nn.ReLU(inplace=True)]
            c_in = head_channels
        self.head = nn.Sequential(*layers, nn.Conv2d(head_channels, num_keypoints, 1))
        self.stride = 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def heatmap_loss(pred: torch.Tensor, target: torch.Tensor, vis: torch.Tensor,
                 fg_weight: float = 20.0) -> torch.Tensor:
    """Foreground-weighted, visibility-masked MSE.

    Plain MSE lets the network collapse to all-zero heatmaps (~99% of pixels
    are background). Up-weighting pixels near each keypoint prevents that.
    Invisible keypoints still get a (background-only) penalty so the network
    learns to stay quiet when a point is outside the crop.
    """
    w_pix = 1.0 + fg_weight * target
    w_vis = (0.25 + 0.75 * vis)[:, :, None, None]
    return ((pred - target) ** 2 * w_pix * w_vis).mean() * 100.0
