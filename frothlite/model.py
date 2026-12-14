"""FrothLite boundary prediction with a shared four-direction relation head."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# Direction indices refer to (row, column) offsets in image coordinates.
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
RELATION_CLASSES = ("SEP", "SAME", "NEUTRAL")
_RADIUS = 4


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
    """Mix channels before and after two four-group spatial convolutions."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, groups=4, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, groups=4, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _shift(z: Tensor, dr: int, dc: int) -> Tensor:
    """Read z at p + (dr, dc) with zero padding outside the image."""
    h, w = z.shape[-2:]
    padded = F.pad(z, (_RADIUS,) * 4)
    row, col = _RADIUS + dr, _RADIUS + dc
    return padded[:, :, row : row + h, col : col + w]


class FrothLite(nn.Module):
    """HHLB encoder-decoder with base logits and bounded relation correction."""

    def __init__(self) -> None:
        super().__init__()
        # Reproduce the original initialization order, including replacement of
        # the deep blocks, so seeded training starts from the same parameters.
        self.enc1 = _double_conv(3, 9)
        self.enc2 = _double_conv(9, 18)
        self.enc3 = _double_conv(18, 36)
        self.enc4 = _double_conv(36, 72)
        self.center = _double_conv(72, 144)
        self.dec4 = _double_conv(216, 72)
        self.dec3 = _double_conv(108, 36)
        self.dec2 = _double_conv(54, 18)
        self.dec1 = _double_conv(27, 9)
        self.out = nn.Conv2d(9, 1, 1)

        self.enc3 = HybridBlock(18, 36)
        self.enc4 = HybridBlock(36, 72)
        self.center = HybridBlock(72, 144)
        self.dec4 = HybridBlock(216, 72)
        self.dec3 = HybridBlock(108, 36)

        self.reduce = nn.Conv2d(9, 4, 1, bias=False)
        self.rel_hidden = nn.Conv2d(12, 8, 1)
        self.rel_out = nn.Conv2d(8, 3, 1)
        self.a = nn.Parameter(torch.tensor(math.log(0.05 / 0.95), dtype=torch.float32))

    def features(self, images: Tensor) -> Tensor:
        """Return the nine full-resolution channels used by both heads."""
        x1 = self.enc1(images)
        x2 = self.enc2(F.max_pool2d(x1, 2))
        x3 = self.enc3(F.max_pool2d(x2, 2))
        x4 = self.enc4(F.max_pool2d(x3, 2))
        x = self.center(F.max_pool2d(x4, 2))
        for skip, decode in (
            (x4, self.dec4),
            (x3, self.dec3),
            (x2, self.dec2),
            (x1, self.dec1),
        ):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decode(torch.cat([x, skip], dim=1))
        return x

    def _predict(
        self, images: Tensor, coords: Tensor | None = None, *, diagnostic: bool = False
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        features = self.features(images)
        base = self.out(features)
        z = self.reduce(features)
        batch, _, h, w = z.shape
        rows = torch.arange(h, device=z.device)[None, None, :, None]
        cols = torch.arange(w, device=z.device)[None, None, None, :]
        max_sep = torch.zeros((batch, 1, h, w), device=z.device, dtype=torch.float32)
        same_sum = torch.zeros_like(max_sep)
        count = torch.zeros((1, 1, h, w), device=z.device, dtype=torch.float32)
        sampled = z.new_zeros((0 if coords is None else len(coords), 3))
        all_logits, all_valid = [], []

        for direction, (dy, dx) in enumerate(DIRECTIONS):
            dr, dc = _RADIUS * dy, _RADIUS * dx
            left = _shift(z, -dr, -dc)
            right = _shift(z, dr, dc)
            descriptor = torch.cat([z, (left - right).abs(), left + right], dim=1)
            logits = self.rel_out(F.relu(self.rel_hidden(descriptor)))

            # Both anchors must lie in the image. Aggregate in float32 even
            # when the pointwise convolutions run under mixed precision.
            valid = (
                (rows >= abs(dr))
                & (rows < h - abs(dr))
                & (cols >= abs(dc))
                & (cols < w - abs(dc))
            )
            q = logits.float().softmax(dim=1)
            max_sep = torch.maximum(max_sep, torch.where(valid, q[:, 0:1], 0.0))
            same_sum = same_sum + torch.where(valid, q[:, 1:2], 0.0)
            count = count + valid.float()

            if coords is not None and coords.numel():
                selected = coords[:, 3] == direction
                b, row, col = coords[selected, :3].unbind(1)
                sampled[selected] = logits[b, :, row, col]
            if diagnostic:
                all_logits.append(logits)
                all_valid.append(valid)

        same = same_sum / count.clamp_min(1.0)
        neg = (1.0 - max_sep) * same
        alpha = 2 * torch.sigmoid(self.a)
        delta = alpha * (max_sep - neg)
        final = base + delta.to(base.dtype)
        extra = dict(alpha=alpha, e_pos=max_sep, e_same=same, e_neg=neg, delta=delta)
        if diagnostic:
            extra.update(
                base=base,
                final=final,
                relation_logits=torch.stack(all_logits, dim=1),
                valid_directions=torch.cat(all_valid, dim=1),
            )
        return final, sampled, extra

    def forward(self, images: Tensor) -> Tensor:
        """Map B x 3 x H x W RGB input to B x 1 x H x W boundary logits."""
        return self._predict(images)[0]

    def forward_train(
        self, images: Tensor, coords: Tensor
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Return boundary logits, sampled N x 3 relation logits and evidence.

        Each integer row of coords is (batch, row, column, direction) with
        valid anchors. The sampled logits follow input order and use the
        class order SEP, SAME, NEUTRAL. Empty (0, 4) coordinates are valid.
        """
        if coords.ndim != 2 or coords.shape[1] != 4:
            raise ValueError("coords must have shape (N, 4)")
        if coords.dtype not in (torch.int32, torch.int64):
            raise TypeError("coords must contain int32 or int64 indices")
        return self._predict(images, coords)

    def diagnostic(self, images: Tensor) -> dict[str, Tensor]:
        """Expose base and final logits, residual, evidence and raw relations.

        relation_logits has shape (B, 4, 3, H, W). The Boolean mask
        valid_directions has shape (1, 4, H, W) and excludes all directions
        with out-of-bounds anchors from the residual calculation.
        """
        return self._predict(images, diagnostic=True)[2]
