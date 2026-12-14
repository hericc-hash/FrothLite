"""GIPT training augmentation and optical evaluation on RGB images in [0, 1]."""

import hashlib
import math

import torch


FAMILIES = ("global_gamma", "spatial_illum", "specular_glare")

# Number of evaluation views per source frame for each optical condition.
CONDITIONS = {
    "clean": 1,
    "global_dark_mod": 1,
    "global_dark_sev": 1,
    "global_bright_mod": 1,
    "spatial_mod": 2,
    "highlight_mod": 2,
    "combined_unseen": 2,
}


def _generator(key):
    digest = hashlib.sha256(key.encode()).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    return torch.Generator(device="cpu").manual_seed(seed)


def _rand(g, low, high):
    return low + (high - low) * float(torch.rand((), generator=g))


def _grid(image):
    h, w = image.shape[-2:]
    return torch.meshgrid(
        torch.linspace(-1, 1, h, device=image.device),
        torch.linspace(-1, 1, w, device=image.device),
        indexing="ij",
    )


def _field(image, g, strength=None):
    y, x = _grid(image)
    phi = _rand(g, 0, 2 * math.pi)
    s1 = -1 if float(torch.rand((), generator=g)) < 0.5 else 1
    s2 = -1 if float(torch.rand((), generator=g)) < 0.5 else 1
    cy, cx = _rand(g, -0.75, 0.75), _rand(g, -0.75, 0.75)
    sigma = _rand(g, 0.40, 0.90)
    ramp = math.cos(phi) * x + math.sin(phi) * y
    spot = torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma * sigma))
    field = 0.55 * s1 * ramp + 0.45 * s2 * spot
    if strength is None:
        strength = _rand(g, 0.15, 0.38)
    return strength * field / field.abs().max().clamp_min(1e-6)


def _glare(image, g, strength=None):
    y, x = _grid(image)
    field = torch.zeros_like(x)
    for _ in range(int(torch.randint(1, 4, (), generator=g))):
        cy, cx = _rand(g, -0.85, 0.85), _rand(g, -0.85, 0.85)
        angle = _rand(g, 0, math.pi)
        short = _rand(g, 3, 8) * 2 / 384
        long = _rand(g, 6, 16) * 2 / 384
        u = math.cos(angle) * (x - cx) + math.sin(angle) * (y - cy)
        v = -math.sin(angle) * (x - cx) + math.cos(angle) * (y - cy)
        field = field + _rand(g, 0.5, 1.0) * torch.exp(-0.5 * ((u / long) ** 2 + (v / short) ** 2))
    if strength is None:
        strength = _rand(g, 0.08, 0.24)
    return strength * field / field.max().clamp_min(1e-6)


def apply_family(image, g, family):
    """Apply one randomly parameterized transform to a single image."""
    x = image.float().clamp(0, 1)
    if family == "global_gamma":
        gain = _rand(g, 0.72, 1.22)
        gamma = _rand(g, 0.85, 1.18)
        return (gain * x.clamp_min(1e-6).pow(gamma)).clamp(0, 1)
    if family == "spatial_illum":
        return (x * torch.exp(_field(x, g))).clamp(0, 1)
    if family == "specular_glare":
        return (x + _glare(x, g)).clamp(0, 1)
    raise ValueError(f"Unknown photometric transform: {family}")


def online_photometric_jitter(image, valid, dataset, seed, epoch, sweep, indices, prob=0.5):
    """Independently draw at most one transform per image, preserving invalid pixels."""
    if not 0 <= prob <= 1:
        raise ValueError("prob must be in [0, 1]")
    if len(indices) != len(image) or len(valid) != len(image):
        raise ValueError("Expected one index and valid mask per image")
    out = image.clone()
    counts = dict.fromkeys(("photo_clean", *FAMILIES), 0)
    for b, idx in enumerate(indices):
        # Keep the original seed namespace and draw order independent of model RNG.
        key = f"R26_PHOTO|ds={dataset}|seed={seed}|ep={epoch}|sw={sweep}|idx={idx}|b={b}"
        g = _generator(key)
        if float(torch.rand((), generator=g)) >= prob:
            counts["photo_clean"] += 1
            continue
        family = FAMILIES[int(torch.randint(0, len(FAMILIES), (), generator=g))]
        changed = apply_family(image[b], g, family)
        out[b] = torch.where(valid[b] > 0.5, changed.to(image.dtype), image[b])
        counts[family] += 1
    return out, counts


def optical_view(image, source_id, condition, rep=0):
    """Return one deterministic optical evaluation view of a C x H x W image.

    Use the original source frame ID and zero-based repetitions from
    range(CONDITIONS[condition]) to evaluate every model on the same views.
    """
    if condition == "clean":
        return image
    if condition == "global_dark_mod":
        return 0.6 * image
    if condition == "global_dark_sev":
        return 0.4 * image
    if condition == "global_bright_mod":
        return (1.25 * image).clamp(0, 1)

    g = _generator(f"R26_OPTICAL|sid={source_id}|condition={condition}|rep={rep}")
    if condition == "spatial_mod":
        return (image * torch.exp(_field(image, g, 0.45))).clamp(0, 1)
    if condition == "highlight_mod":
        return (image + _glare(image, g, 0.28)).clamp(0, 1)
    if condition == "combined_unseen":
        illuminated = image.clamp_min(1e-6).pow(1.10) * torch.exp(_field(image, g, 0.35))
        return (illuminated + _glare(image, g, 0.20)).clamp(0, 1)
    raise ValueError(f"Unknown optical condition: {condition}")
