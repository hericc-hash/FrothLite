"""Segmentation, weak-wall, topological, and 4-CC flotation soft-sensing metrics."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label, sobel
from scipy.stats import wasserstein_distance

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def boundary_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Compute strict Dice, Precision, Recall, BF1@1, BF1@2, and HD95."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    tp = float(np.logical_and(p, g).sum())
    ps = float(p.sum())
    gs = float(g.sum())
    dice = (2.0 * tp) / (ps + gs) if (ps + gs) > 0 else 1.0
    prec = tp / ps if ps > 0 else 0.0
    rec = tp / gs if gs > 0 else 0.0

    if ps == 0 and gs == 0:
        return dict(dice=1.0, precision=1.0, recall=1.0, bf1_at_1=1.0, bf1_at_2=1.0, hd95=0.0)
    if ps == 0 or gs == 0:
        return dict(dice=0.0, precision=0.0, recall=0.0, bf1_at_1=0.0, bf1_at_2=0.0, hd95=float(max(p.shape)))

    dt_g = distance_transform_edt(~g)
    dt_p = distance_transform_edt(~p)
    d_p2g = dt_g[p]
    d_g2p = dt_p[g]

    out = dict(dice=dice, precision=prec, recall=rec)
    for tol in (1, 2):
        bp = float((d_p2g <= tol).mean())
        br = float((d_g2p <= tol).mean())
        out[f"bf1_at_{tol}"] = (2.0 * bp * br / (bp + br)) if (bp + br) > 0 else 0.0
    out["hd95"] = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
    return out


def weak_wall_recall(rgb_u8: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Recall on the lowest-25% Sobel gradient quartile of ground-truth wall pixels."""
    gray = rgb_u8.astype(np.float32).mean(axis=2) / 255.0
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    g = gt.astype(bool)
    if not g.any():
        return dict(weak_br_at_0=0.0, weak_br_at_1=0.0, weak_br_at_2=0.0)
    q25 = float(np.percentile(mag[g], 25))
    weak_g = g & (mag <= q25)
    p = pred.astype(bool)
    if not p.any():
        return dict(weak_br_at_0=0.0, weak_br_at_1=0.0, weak_br_at_2=0.0)
    dt_p = distance_transform_edt(~p)
    d = dt_p[weak_g]
    return dict(
        weak_br_at_0=float((d <= 0.0).mean()),
        weak_br_at_1=float((d <= 1.0).mean()),
        weak_br_at_2=float((d <= 2.0).mean()),
    )


def topology_vi(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """4-connected Variation of Information merge (under-seg) and split (over-seg) entropy (bits)."""
    p_reg, _ = label(~pred.astype(bool), structure=CROSS)
    g_reg, _ = label(~gt.astype(bool), structure=CROSS)
    valid = (p_reg > 0) & (g_reg > 0)
    if not valid.any():
        return dict(vi_merge=0.0, vi_split=0.0)

    p_ids = p_reg[valid].astype(np.int64)
    g_ids = g_reg[valid].astype(np.int64)
    n_tot = float(len(p_ids))
    max_g = int(g_ids.max()) + 1
    joint_keys = p_ids * max_g + g_ids
    uniq_j, cnt_j = np.unique(joint_keys, return_counts=True)
    _, cnt_p = np.unique(p_ids, return_counts=True)
    _, cnt_g = np.unique(g_ids, return_counts=True)

    p_j = cnt_j / n_tot
    p_p = cnt_p / n_tot
    p_g = cnt_g / n_tot
    h_j = -float(np.sum(p_j * np.log2(p_j)))
    h_p = -float(np.sum(p_p * np.log2(p_p)))
    h_g = -float(np.sum(p_g * np.log2(p_g)))
    # H(G | P) = VI-Merge (coalescence), H(P | G) = VI-Split
    return dict(vi_merge=max(0.0, h_j - h_p), vi_split=max(0.0, h_j - h_g))


def extract_bubble_diameters(boundary: np.ndarray, valid: np.ndarray | None = None, min_area: int = 10) -> np.ndarray:
    """Extract equivalent circular diameters (px) of closed interior bubbles via 4-CC.

    Excludes border-touching truncated bubbles and speckles with area < min_area px^2.
    """
    b = boundary.astype(bool)
    v = np.ones_like(b, dtype=bool) if valid is None else valid.astype(bool)
    regions, n = label((~b) & v, structure=CROSS)
    safe = binary_erosion(v, structure=CROSS, border_value=0)
    sizes = np.bincount(regions.ravel(), minlength=n + 1)
    sizes[np.unique(regions[~safe])] = 0
    sizes[0] = 0
    return 2.0 * np.sqrt(sizes[sizes >= min_area] / np.pi)


def soft_sensing_readout(boundary: np.ndarray, valid: np.ndarray | None = None, min_area: int = 10) -> dict[str, float]:
    """Compute online flotation soft-sensing indicators (N, d32, D50) from a binary boundary mask."""
    d = extract_bubble_diameters(boundary, valid=valid, min_area=min_area)
    n = len(d)
    if n == 0:
        return dict(N_pred=0, d32_pred=float("nan"), D50_pred=float("nan"))
    d32 = float(np.sum(d ** 3) / np.sum(d ** 2))
    d50 = float(np.median(d))
    return dict(N_pred=int(n), d32_pred=d32, D50_pred=d50)


def soft_sensing_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    """Compute RE_N, Bias_N, RE_d32, RE_D50, and BSD Wasserstein distance W1 (px)."""
    ref_d = extract_bubble_diameters(gt, valid=valid)
    pred_d = extract_bubble_diameters(pred, valid=valid)
    ng, npred = len(ref_d), len(pred_d)
    if ng == 0:
        return dict(N_gt=0, N_pred=npred, RE_N=float("nan"), Bias_N=float("nan"), RE_d32=float("nan"), RE_D50=float("nan"), BSD_W1=float("nan"))
    re_n = abs(npred - ng) / ng
    bias_n = (npred - ng) / ng
    if npred == 0:
        return dict(N_gt=ng, N_pred=0, RE_N=re_n, Bias_N=bias_n, RE_d32=float("nan"), RE_D50=float("nan"), BSD_W1=float("nan"))
    d32_g = float(np.sum(ref_d ** 3) / np.sum(ref_d ** 2))
    d32_p = float(np.sum(pred_d ** 3) / np.sum(pred_d ** 2))
    d50_g = float(np.median(ref_d))
    d50_p = float(np.median(pred_d))
    return dict(
        N_gt=int(ng),
        N_pred=int(npred),
        RE_N=float(re_n),
        Bias_N=float(bias_n),
        RE_d32=float(abs(d32_p - d32_g) / d32_g),
        RE_D50=float(abs(d50_p - d50_g) / d50_g),
        BSD_W1=float(wasserstein_distance(ref_d, pred_d)),
    )
