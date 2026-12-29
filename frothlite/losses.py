"""Training losses for FrothLite v2: Soft Dice + 2-px Boundary-Band Unidirectional Consistency."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import Tensor

DEFAULT_W_PROB_MAX = 1.9581923190
DEFAULT_WARMUP_EPOCHS = 20


def soft_dice_loss(logits: Tensor, targets: Tensor, valid: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Masked FP32 Soft Dice loss computed per sample then averaged."""
    probs = torch.sigmoid(logits.float())
    targets = targets.float()
    if valid is not None:
        v = (valid > 0.5).float()
        probs = probs * v
        targets = targets * v
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return (1.0 - dice).mean()


def boundary_band_mask(targets: Tensor, valid: Tensor, radius_px: float = 2.0) -> Tensor:
    """Compute binary 2-px boundary band mask W = V & (EDT(~Y) <= radius_px)."""
    t_np = (targets.detach().cpu().numpy() > 0.5)
    v_np = (valid.detach().cpu().numpy() > 0.5)
    out = np.zeros_like(t_np, dtype=np.float32)
    for i in range(t_np.shape[0]):
        y = t_np[i, 0]
        if y.any():
            dist = distance_transform_edt(~y)
            band = (dist <= radius_px) & v_np[i, 0]
        else:
            band = np.zeros_like(y, dtype=bool)
        out[i, 0] = band.astype(np.float32)
    return torch.from_numpy(out).to(device=targets.device, dtype=torch.float32)


def consistency_warmup_weight(epoch: int, w_max: float = DEFAULT_W_PROB_MAX, warmup_epochs: int = DEFAULT_WARMUP_EPOCHS) -> float:
    """20-epoch linear warmup schedule: w(e) = w_max * min(1, e / warmup_epochs)."""
    if warmup_epochs <= 0:
        return float(w_max)
    return float(w_max) * min(1.0, max(0.0, float(epoch) / float(warmup_epochs)))


def boundary_band_consistency_loss(
    logits_clean: Tensor,
    logits_perturbed: Tensor,
    band_mask: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Unidirectional stop-gradient FP32 MSE inside the 2-px boundary band."""
    p_clean = torch.sigmoid(logits_clean.float()).detach()
    p_pert = torch.sigmoid(logits_perturbed.float())
    w = band_mask.float()
    sq = (p_pert - p_clean).pow(2) * w
    return sq.sum() / w.sum().clamp_min(eps)
