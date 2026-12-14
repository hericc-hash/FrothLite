"""FrothLite boundary segmentation and directional relation objectives."""

from torch.nn import functional as F


def dice_loss(logits, target, valid):
    """Masked soft Dice on the fused boundary logits, reduced over the batch."""
    probability = logits.float().sigmoid()
    numerator = 2 * (valid * probability * target).sum() + 0.001
    denominator = (valid * probability).sum() + (valid * target).sum() + 0.001
    return 1.0 - numerator / denominator


def relation_loss(logits, labels):
    """Average per-class cross entropies for sampled, pre-softmax N x 3 logits."""
    terms, weights = [], []
    # SEP, SAME, NEUTRAL. A missing class contributes to neither sum.
    for cls, weight in enumerate((1.0, 1.0, 0.5)):
        select = labels == cls
        if select.any():
            terms.append(weight * F.cross_entropy(logits[select].float(), labels[select]))
            weights.append(weight)
    return sum(terms) / sum(weights) if terms else logits.float().new_zeros(())


def total_loss(logits, target, valid, relation_logits, labels):
    """Return the combined objective and the two unscaled loss terms."""
    seg = dice_loss(logits, target, valid)
    rel = relation_loss(relation_logits, labels)
    return seg + 0.2 * rel, seg, rel
