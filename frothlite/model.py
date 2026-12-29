"""FrothLite v2 (HHLB-HW-C16): Hardware-software co-designed pure-convolutional backbone.

Guided by on-board Rockchip RK3568 NPU profiling (RKNN_QUERY_PERF_DETAIL),
replacing four bilinear Resize operators with hardware-native nearest-neighbor
upsampling halves NPU latency and frees budget to widen shallow full-rank
layers from C0=9 to C0=16 (758,529 parameters, 1.09 MB INT8, 54.13 ms / 18.47 FPS).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _double_conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class HybridBlock(nn.Module):
    """Deep-stage grouped hybrid block (1x1 -> 2x 3x3 grouped g=4 -> 1x1)."""

    def __init__(self, cin: int, cout: int, groups: int = 4) -> None:
        super().__init__()
        if cout % groups != 0:
            raise ValueError(f"cout ({cout}) must be divisible by groups ({groups})")
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class HHLB_HW(nn.Module):
    """Hierarchical Hybrid Lightweight Backbone (Hardware-Aware).

    Default configuration (base=16, up_mode='nearest') is FrothLite v2 (HHLB-HW-C16):
      - Shallow stages (enc1, enc2, dec2, dec1): Full-rank 3x3 DoubleConv
      - Deep stages (enc3, enc4, center, dec4, dec3): 4-group HybridBlock
      - Upsampling: hardware-native nearest-neighbor interpolation (0 CPU fallback)
      - Deployable parameters: 758,529 (base=16) or 241,516 (base=9)
    """

    def __init__(self, base: int = 16, up_mode: str = "nearest") -> None:
        super().__init__()
        if up_mode not in ("nearest", "bilinear"):
            raise ValueError(f"Unsupported up_mode: {up_mode}")
        self.base = base
        self.up_mode = up_mode
        b = base

        self.enc1 = _double_conv(3, b)
        self.enc2 = _double_conv(b, 2 * b)
        self.enc3 = HybridBlock(2 * b, 4 * b)
        self.enc4 = HybridBlock(4 * b, 8 * b)
        self.center = HybridBlock(8 * b, 16 * b)
        self.dec4 = HybridBlock(24 * b, 8 * b)
        self.dec3 = HybridBlock(12 * b, 4 * b)
        self.dec2 = _double_conv(6 * b, 2 * b)
        self.dec1 = _double_conv(3 * b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def features(self, x: Tensor) -> Tensor:
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        d = self.enc4(F.max_pool2d(c, 2))
        h = self.center(F.max_pool2d(d, 2))
        for skip, decoder in ((d, self.dec4), (c, self.dec3), (b, self.dec2), (a, self.dec1)):
            if self.up_mode == "bilinear":
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            else:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = decoder(torch.cat([h, skip], dim=1))
        return h

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.features(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# Default alias for FrothLite v2
FrothLite = HHLB_HW
