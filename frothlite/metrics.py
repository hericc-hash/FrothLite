"""Per-image diagnostics for binary masks with boundary pixels marked True."""

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    generate_binary_structure,
    label,
    sobel,
)


_CROSS = generate_binary_structure(2, 1)


def _masks(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if pred.ndim != 2 or pred.shape != truth.shape:
        raise ValueError("Expected equally sized H x W boundary masks")
    return pred, truth


def _distances(source, target):
    """Distance from each source boundary pixel to the nearest target boundary."""
    return distance_transform_edt(~target)[source] if source.any() else np.empty(0)


def metrics(pred, true):
    """Overlap, boundary F1 at pixel tolerances 1–3, and symmetric HD95."""
    pred, true = _masks(pred, true)
    tp = int(np.count_nonzero(pred & true))
    fp = int(np.count_nonzero(pred & ~true))
    fn = int(np.count_nonzero(~pred & true))
    union = tp + fp + fn
    dice = 2 * tp / (2 * tp + fp + fn) if union else 1.0
    iou = tp / union if union else 1.0
    precision = tp / (tp + fp) if tp + fp else float(not union)
    recall = tp / (tp + fn) if tp + fn else float(not union)

    if pred.any() and true.any():
        to_true, to_pred = _distances(pred, true), _distances(true, pred)
        bf = {}
        for tol in (1, 2, 3):
            bp = float(np.mean(to_true <= tol))
            br = float(np.mean(to_pred <= tol))
            bf[f"bf1_at_{tol}"] = 2 * bp * br / (bp + br) if bp + br else 0.0
        # Take the larger of the two directed percentiles.
        hd95 = float(max(np.percentile(to_true, 95), np.percentile(to_pred, 95)))
    else:
        bf = {f"bf1_at_{tol}": float(not union) for tol in (1, 2, 3)}
        hd95 = float(np.hypot(*pred.shape)) if union else 0.0
    return dict(
        dice=dice, iou=iou, precision=precision, recall=recall, **bf,
        hd95=hd95, tp=tp, fp=fp, fn=fn,
    )


def distance_bins(pred, truth):
    """Count false positives and negatives in the original EDT distance bins."""
    pred, truth = _masks(pred, truth)
    out = {}
    for prefix, dist in (("fp", _distances(pred, truth)), ("fn", _distances(truth, pred))):
        for low, high in ((0, 1), (1, 2), (2, 4)):
            out[f"{prefix}_distance_{low}_{high}"] = int(((dist > low) & (dist <= high)).sum())
        out[f"{prefix}_distance_gt4"] = int((dist > 4).sum())
    return out


def weak_scores(rgb, pred, truth):
    """Stratify reference boundary recall by the Sobel magnitude of RGB luminance.

    RGB values are on the 0–255 scale. Ties at the first quartile are weak.
    An empty stratum has undefined recall. An empty reference yields no records.
    """
    pred, truth = _masks(pred, truth)
    if not truth.any():
        return []
    rgb = np.asarray(rgb)
    if rgb.shape != (*truth.shape, 3):
        raise ValueError("Expected an H x W x 3 RGB image aligned with the masks")
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255
    magnitude = np.hypot(sobel(gray, axis=1), sobel(gray, axis=0))
    q = float(np.quantile(magnitude[truth], 0.25))
    distance = distance_transform_edt(~pred)
    rows = []
    for name, subset in (("weak_q25", truth & (magnitude <= q)),
                         ("strong_top75", truth & (magnitude > q))):
        d = distance[subset]
        row = dict(stratum=name, n=int(d.size), q25=q)
        for tol in (0, 1, 2):
            row[f"br_at_{tol}"] = float((d <= tol).mean()) if d.size else float("nan")
        rows.append(row)
    return rows


def _entropy(probability):
    return float(-(probability * np.log2(probability)).sum())


def _vi(reference, prediction, support):
    """Return merge H(reference|prediction), split H(prediction|reference) in bits."""
    g = reference[support].astype(np.int64)
    p = prediction[support].astype(np.int64)
    n = len(g)
    if not n:
        return None, None, 0
    # A sparse contingency table avoids a dense region-by-region matrix.
    base = int(p.max()) + 1
    pairs, counts = np.unique(g * base + p, return_counts=True)
    g_counts = np.bincount(pairs // base, weights=counts)
    p_counts = np.bincount(pairs % base, weights=counts)
    joint = _entropy(counts / n)
    hg = _entropy(g_counts[g_counts > 0] / n)
    hp = _entropy(p_counts[p_counts > 0] / n)
    return max(0.0, joint - hp), max(0.0, joint - hg), n


def _fixed_vi(reference, prediction, valid):
    """Assign every reference interior pixel a prediction within its valid component."""
    fixed = np.zeros_like(prediction)
    components, count = label(valid, structure=_CROSS)
    for index in range(1, count + 1):
        domain = components == index
        support = (reference > 0) & domain
        if not support.any():
            continue
        available = (prediction > 0) & domain
        if not available.any():
            return None, None, 0, 1
        indices = distance_transform_edt(~available, return_distances=False, return_indices=True)
        fixed[support] = prediction[tuple(indices)][support]
    return (*_vi(reference, fixed, reference > 0), 0)


def topology(pred, truth, valid=None):
    """Measure variation of information and enclosure errors on 4-connected interiors.

    Common support excludes both sets of boundaries. Fixed support retains all
    reference interiors, using nearest predicted interior assignments. A valid
    component without any predicted interior may make fixed support infeasible.
    """
    pred, truth = _masks(pred, truth)
    valid = np.ones_like(truth) if valid is None else np.asarray(valid, bool)
    if valid.shape != truth.shape:
        raise ValueError("Expected a valid mask aligned with the boundary masks")

    reference_inside, predicted_inside = ~truth & valid, ~pred & valid
    reference, n_ref = label(reference_inside, structure=_CROSS)
    prediction, n_pred = label(predicted_inside, structure=_CROSS)
    merge, split, n = _vi(reference, prediction, reference_inside & predicted_inside)
    fixed_merge, fixed_split, fixed_n, failed = _fixed_vi(reference, prediction, valid)
    ref_n = int(reference_inside.sum())
    valid_n = max(1, valid.sum())

    # Regions touching the outside of the valid domain are not enclosed.
    edge = ~binary_erosion(valid, structure=_CROSS, border_value=0)
    enclosed_ref = n_ref - int(np.count_nonzero(np.unique(reference[edge])))
    enclosed_pred = n_pred - int(np.count_nonzero(np.unique(prediction[edge])))
    return dict(
        vi_merge=merge,
        vi_split=split,
        coverage=n / ref_n if ref_n else None,
        support_pixels=n,
        reference_inside_pixels=ref_n,
        fixed_vi_merge=fixed_merge,
        fixed_vi_split=fixed_split,
        fixed_support_pixels=fixed_n,
        fixed_failed=failed,
        enclosed_ref=enclosed_ref,
        enclosed_pred=enclosed_pred,
        enclosed_signed=enclosed_pred - enclosed_ref,
        enclosed_abs=abs(enclosed_pred - enclosed_ref),
        reference_regions=n_ref,
        predicted_regions=n_pred,
        ref_positive_fraction=float((truth & valid).sum() / valid_n),
        pred_positive_fraction=float((pred & valid).sum() / valid_n),
    )
