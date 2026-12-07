"""One encoder over view 0 for slot attention (1/4 map), the refine reads and the pixel Gaussians (full map): a
U-Net on ImageNet ResNet34 (frozen batch norm), with frozen DINOv2 patch tokens fused at 1/4."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34
from torchvision.ops.misc import FrozenBatchNorm2d

from gsod.model.layers import conv_block

DINO_NAME, DINO_DIM, PATCH = "dinov2_vits14", 384, 14
TOKEN_DIVISOR = 4  # slot tokens and DINO's patch grid: (s / 4)^2 for an s x s input
STRIDE = 16  # ResNet34 down to layer3: the input side must be a multiple
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet
RESNET_DIMS = (64, 64, 128, 256)  # stem (1/2), layer1 (1/4), layer2 (1/8), layer3 (1/16)


def load_dino() -> nn.Module:
    """Frozen DINOv2: the hub cache if there (no network, e.g. compute nodes); else downloaded into it."""
    local = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if local.is_dir():
        dino = torch.hub.load(str(local), DINO_NAME, source="local")
    else:
        dino = torch.hub.load("facebookresearch/dinov2", DINO_NAME)
    return dino.eval().requires_grad_(False)


class SharedEncoder(nn.Module):
    """B x 3 x H x W image in [0, 1] -> slot features (B, C, s/4, s/4), pixel features (B, C, s, s); s = in_size,
    C = z_dim."""

    def __init__(self, z_dim: int, in_size: int):
        super().__init__()
        assert in_size % STRIDE == 0, f"encoder input side must be a multiple of {STRIDE}"
        self.in_size, self.token_side = in_size, in_size // TOKEN_DIVISOR
        self.dino = load_dino()
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1, norm_layer=FrozenBatchNorm2d)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.layer1, self.layer2, self.layer3 = nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3
        c0, c1, c2, c3 = RESNET_DIMS
        self.dino_proj = conv_block(DINO_DIM, z_dim)
        self.up3 = conv_block(c3, z_dim, up=True)  # 1/16 -> 1/8
        self.up2 = conv_block(z_dim + c2, z_dim, up=True)  # 1/8 -> 1/4
        self.slot = conv_block(z_dim + c1 + z_dim, z_dim)  # 1/4 with layer1 and DINO: the slot features
        self.up1 = conv_block(z_dim, z_dim, up=True)  # 1/4 -> 1/2
        self.up0 = conv_block(z_dim + c0, z_dim, up=True)  # 1/2 -> 1
        self.pixel = conv_block(z_dim + 3, z_dim)  # full size with the image: the pixel features

    def train(self, mode: bool = True) -> SharedEncoder:
        super().train(mode)
        self.dino.eval()  # frozen: always eval
        return self

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        image = F.interpolate(images, size=self.in_size, mode="bilinear", align_corners=False, antialias=True)
        x = (image - image.new_tensor(MEAN)[:, None, None]) / image.new_tensor(STD)[:, None, None]
        with torch.no_grad():
            dino_in = F.interpolate(x, size=self.token_side * PATCH, mode="bilinear", align_corners=False)
            tokens = self.dino.forward_features(dino_in)["x_norm_patchtokens"]  # (B, (s/4)^2, DINO_DIM)
        dino = tokens.transpose(1, 2).unflatten(2, (self.token_side, self.token_side))
        s0 = self.stem(x)
        s1 = self.layer1(s0)
        s2 = self.layer2(s1)
        y = self.up2(torch.cat([self.up3(self.layer3(s2)), s2], 1))
        slot = self.slot(torch.cat([y, s1, self.dino_proj(dino)], 1))
        y = self.up0(torch.cat([self.up1(slot), s0], 1))
        return slot, self.pixel(torch.cat([y, image], 1))
