"""The custom U-Net from the project notebook, with the starting width as a setting.

The notebook used base=64 (about 24 million parameters). base=32 is a quarter of
the size, runs comfortably on a laptop CPU, and is what the saved weights use.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16
        self.enc1 = self._conv(in_channels, c1)
        self.enc2 = self._conv(c1, c2)
        self.enc3 = self._conv(c2, c3)
        self.enc4 = self._conv(c3, c4)

        # The second convolution is dilated, so the bottleneck sees a wider area.
        self.bottleneck = nn.Sequential(
            nn.Conv2d(c4, c5, 3, padding=1), nn.BatchNorm2d(c5), nn.LeakyReLU(inplace=True),
            nn.Conv2d(c5, c5, 3, padding=2, dilation=2), nn.BatchNorm2d(c5), nn.LeakyReLU(inplace=True),
            nn.Dropout(0.5),
        )

        # Each decoder step receives the previous step joined with its skip connection.
        self.dec4 = self._up(c5, c4)
        self.dec3 = self._up(c4 * 2, c3)
        self.dec2 = self._up(c3 * 2, c2)
        self.dec1 = self._up(c2 * 2, c1)
        self.final = nn.Conv2d(c1 * 2, out_channels, 1)

    @staticmethod
    def _conv(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(inplace=True),
            nn.Dropout(0.3),
        )

    @staticmethod
    def _up(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(nn.ConvTranspose2d(i, o, 2, stride=2), nn.BatchNorm2d(o), nn.LeakyReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        b = self.bottleneck(F.max_pool2d(e4, 2))
        d4 = torch.cat((self.dec4(b), e4), 1)
        d3 = torch.cat((self.dec3(d4), e3), 1)
        d2 = torch.cat((self.dec2(d3), e2), 1)
        d1 = torch.cat((self.dec1(d2), e1), 1)
        return self.final(d1)


def combined_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """0.4 x cross-entropy + 0.4 x Dice + 0.2 x IoU, as in the notebook."""
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter, total = (p * target).sum(dims), p.sum(dims) + target.sum(dims)
    dice = 1 - ((2 * inter + smooth) / (total + smooth)).mean()
    iou = 1 - ((inter + smooth) / (total - inter + smooth)).mean()
    return 0.4 * bce + 0.4 * dice + 0.2 * iou
