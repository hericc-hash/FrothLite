"""Deterministic D4 training views and video-interleaved minibatches."""

from __future__ import annotations

import hashlib
import math
from itertools import zip_longest

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F


_SIZE = 384
_BATCH_SIZE = 8


def _generator(key: str) -> torch.Generator:
    digest = hashlib.sha256(key.encode()).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    return torch.Generator(device="cpu").manual_seed(seed)


def _d4_view(row: dict, transform: int) -> tuple[Tensor, Tensor]:
    """Rotate and optionally reflect at native resolution, then resize."""
    with Image.open(row["image"]) as image:
        rgb = image.convert("RGB")
    with Image.open(row["mask"]) as image:
        mask = image.convert("L")
    if rgb.size != mask.size:
        raise ValueError(f"Image and mask sizes differ for {row['source_frame_id']}")

    turns, flip = divmod(transform, 2)
    # Expanding keeps rectangular custom inputs intact on a quarter turn.
    rgb = rgb.rotate(90 * turns, expand=True)
    mask = mask.rotate(90 * turns, expand=True)
    if flip:
        rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    rgb = rgb.resize((_SIZE, _SIZE), Image.Resampling.BILINEAR)
    mask = mask.resize((_SIZE, _SIZE), Image.Resampling.NEAREST)
    image = torch.from_numpy(np.array(rgb, dtype=np.float32).transpose(2, 0, 1) / 255)
    target = torch.from_numpy((np.asarray(mask) <= 127).astype(np.float32))[None]
    return image, target


def _rotate(image: Tensor, target: Tensor, angle: float) -> tuple[Tensor, Tensor, Tensor]:
    """Apply the same rotation to RGB and mask, marking padded pixels invalid."""
    if angle == 0:
        return image, target, torch.ones_like(target)

    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    theta = torch.tensor([[[c, -s, 0.0], [s, c, 0.0]]], dtype=torch.float32)
    grid = F.affine_grid(theta, (1, 1, _SIZE, _SIZE), align_corners=False)
    image = F.grid_sample(image[None], grid, mode="bilinear", align_corners=False)[0]
    target = F.grid_sample(target[None], grid, mode="nearest", align_corners=False)[0]
    # Exclude samples whose bilinear footprint extends beyond the source grid.
    safe = 1 - 1 / _SIZE
    valid = (grid[0].abs() <= safe).all(dim=-1)[None].float()
    return image, target * valid, valid


class TrainingViews:
    """Generate one view per original frame on demand.

    Each row provides image and mask paths, video_group and source_frame_id.
    Use one row per original frame. Row order determines both the order of
    video groups and the per-frame random streams used during training.
    """

    def __init__(self, rows: list[dict]) -> None:
        if not rows:
            raise ValueError("Training requires at least one frame")
        self.rows = rows
        groups = {}
        for idx, row in enumerate(rows):
            groups.setdefault(row["video_group"], []).append(idx)
        self.groups = list(groups.values())

    def batches(self, seed: int, epoch: int, sweep: int) -> list[list[int]]:
        """Shuffle each video and interleave groups in first-appearance order.

        Each frame occurs once per sweep. The last batch may contain fewer
        than eight frames when the dataset size is not a multiple of eight.
        """
        g = _generator(f"R29_PERM|seed={seed}|ep={epoch}|sw={sweep}")
        shuffled = []
        for group in self.groups:
            perm = torch.randperm(len(group), generator=g).tolist()
            shuffled.append([group[i] for i in perm])
        order = [idx for step in zip_longest(*shuffled) for idx in step if idx is not None]
        return [order[i : i + _BATCH_SIZE] for i in range(0, len(order), _BATCH_SIZE)]

    def _sample(
        self, idx: int, seed: int, epoch: int, sweep: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        g = _generator(f"R29_GEOM|mode=d4_clean|seed={seed}|ep={epoch}|sw={sweep}|idx={idx}")
        transform = int(torch.randint(0, 8, (), generator=g))
        image, target = _d4_view(self.rows[idx], transform)
        angle = 0.0
        if float(torch.rand((), generator=g)) < 0.5:
            angle = -15 + 30 * float(torch.rand((), generator=g))
        return _rotate(image, target, angle)

    def batch(
        self, indices: list[int], seed: int, epoch: int, sweep: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return CPU float32 tensors for RGB, boundary targets and validity.

        Images have shape (B, 3, 384, 384) and values in [0, 1]. Both masks
        have shape (B, 1, 384, 384). Dark pixels (grayscale <= 127) denote
        boundaries. Pass the original row indices returned by batches().
        """
        items = [self._sample(idx, seed, epoch, sweep) for idx in indices]
        images, targets, valid = zip(*items)
        return torch.stack(images), torch.stack(targets), torch.stack(valid)
