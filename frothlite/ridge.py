"""Ridge-TA training targets from a binary boundary mask and its valid domain."""

import zlib

import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum_filter, minimum_filter


# (row, column) offsets, in the same order as the relation head.
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))
IGNORE, SEP, SAME, NEUTRAL = -1, 0, 1, 2
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def ridge_radius(boundary):
    """Maximum local deletion radius, in pixels, at each candidate center."""
    ridge = maximum_filter(distance_transform_edt(boundary), size=5)
    return np.clip(np.ceil(ridge - 0.45).astype(np.int32), 1, 3)


def _components(interior):
    return label(interior, structure=CROSS)[0]


class RidgeTargets:
    """Cache global component IDs and the Ridge-EDT gate for one training mask."""

    def __init__(self, boundary, valid):
        self.boundary = np.asarray(boundary, dtype=bool)
        valid = np.asarray(valid, dtype=bool)
        if self.boundary.ndim != 2 or valid.shape != self.boundary.shape:
            raise ValueError("Expected two equally sized H x W masks")
        self.regions = _components(valid & ~self.boundary)
        # A candidate needs a completely valid 17 x 17 neighborhood.
        self.window_valid = minimum_filter(valid, size=17, mode="constant", cval=0)
        self.radius = ridge_radius(self.boundary)

    def labels_at(self, row, col):
        """Label the four anchor pairs at a center. IGNORE pairs are not trained."""
        h, w = self.boundary.shape
        if not (0 <= row < h and 0 <= col < w and self.window_valid[row, col]):
            return [IGNORE] * len(DIRS)

        window = np.s_[row - 8:row + 9, col - 8:col + 9]
        wall = self.boundary[window]
        regions = self.regions[window]
        before = None
        after = {}
        targets = []
        for dr, dc in DIRS:
            a = (8 - 4 * dr, 8 - 4 * dc)
            b = (8 + 4 * dr, 8 + 4 * dc)
            ra, rb = regions[a], regions[b]
            if not ra or not rb:
                targets.append(IGNORE)
                continue

            target = NEUTRAL
            if wall[8, 8] and ra != rb:
                for radius in range(1, self.radius[row, col] + 1):
                    if radius not in after:
                        interior = ~wall
                        span = slice(8 - radius, 9 + radius)
                        interior[span, span] = True
                        after[radius] = _components(interior)
                    edited = after[radius]
                    if edited[a] != edited[b]:
                        continue
                    # The original 3 x 3 rule is unconditional. Larger deletions
                    # must join exactly the two anchor regions on first contact.
                    if radius == 1:
                        target = SEP
                    else:
                        touched = set(np.unique(regions[edited == edited[a]])) - {0}
                        if touched == {ra, rb}:
                            target = SEP
                    break
            elif not wall[8, 8] and ra == rb:
                clear = all(not wall[8 + t * dr, 8 + t * dc] for t in range(-4, 5))
                if clear and dr and dc:
                    # A diagonal ray alone does not imply local 4-connectivity.
                    if before is None:
                        before = _components(~wall)
                    clear = before[a] == before[b]
                if clear:
                    target = SAME
            targets.append(target)
        return targets


def sampling_seed(seed, epoch, asset):
    """Reproduce the sampler RNG without embedding machine-specific paths.

    For the paper split, asset is (byte length, CRC32) for a fixed suffix
    of the original RNG key. The CRC difference from changing the initial
    state is independent of the suffix contents for equal-length strings.
    A custom dataset can use a stable frame name directly.
    """
    prefix = f"{seed}|{epoch}|".encode()
    if isinstance(asset, str):
        return zlib.crc32(prefix + f"{asset}|sbsl".encode())
    length, crc = asset
    if not (0 < length <= 65536 and 0 <= crc <= 0xFFFFFFFF):
        raise ValueError("Invalid sampler metadata")
    zeros = bytes(length)
    return zlib.crc32(prefix + zeros) ^ zlib.crc32(zeros) ^ crc


def sample_one(boundary, valid, seed, epoch, asset):
    """Draw centers by geometry before assigning or filtering direction labels."""
    targets = RidgeTargets(boundary, valid)
    y = targets.boundary
    interior = ~y & targets.window_valid
    distance = distance_transform_edt(~y)
    pools = (
        (y & targets.window_valid, 32),
        (interior & (distance <= 4), 32),
        (interior & (distance > 4), 16),
    )
    rng = np.random.default_rng(sampling_seed(seed, epoch, asset))
    items = []
    for pool, limit in pools:
        flat = np.flatnonzero(pool)
        if not len(flat):
            continue
        chosen = rng.choice(flat, size=min(limit, len(flat)), replace=False)
        for index in chosen:
            row, col = divmod(int(index), y.shape[1])
            for direction, target in enumerate(targets.labels_at(row, col)):
                if target != IGNORE:
                    items.append((row, col, direction, target))
    return items


def batch_sample(y, valid, assets, seed, epoch):
    """Return int64 rows [batch, row, col, direction, class] from B x 1 x H x W masks.

    Use a stable asset identifier per image. Here epoch counts training sweeps
    from one, so each pass gets a distinct deterministic center draw.
    """
    y, valid = np.asarray(y), np.asarray(valid)
    if y.ndim != 4 or y.shape[1] != 1 or valid.shape != y.shape:
        raise ValueError("Expected matching B x 1 x H x W masks")
    if len(assets) != len(y):
        raise ValueError("Expected one asset identifier per image")
    rows = []
    for i, asset in enumerate(assets):
        items = sample_one(y[i, 0], valid[i, 0], seed, epoch, asset)
        rows.extend((i, *item) for item in items)
    return np.asarray(rows, dtype=np.int64).reshape(-1, 5)
