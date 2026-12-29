"""Verification CLI for FrothLite v2: checks SHA-256 hashes, 758,529 params, and CPU inference."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .evaluate import load_mask
from .infer import DEFAULT_WEIGHTS, load_model, predict, save_boundary_png
from .metrics import boundary_metrics, soft_sensing_readout


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    index_path = Path("weights/index.csv")
    assert index_path.exists(), f"Missing {index_path}"
    with index_path.open(newline="", encoding="utf-8") as f:
        entries = list(csv.DictReader(f))
    for row in entries:
        p = Path(row["path"])
        assert p.exists(), f"Missing weight file: {p}"
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        assert actual_bytes == int(row["bytes"]), f"Size mismatch for {p}: {actual_bytes} != {row['bytes']}"
        assert actual_sha == row["sha256"], f"SHA-256 mismatch for {p}"
    print(f"[OK] Verified {len(entries)} weight/RKNN artifacts against weights/index.csv")

    model = load_model(DEFAULT_WEIGHTS, device="cpu")
    n_params = model.count_parameters()
    assert n_params == 758529, f"Expected 758,529 params, got {n_params}"
    print(f"[OK] Loaded HHLB-HW-C16 ({n_params:,} parameters, up_mode={model.up_mode})")

    out_dir = Path("outputs/verification")
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path("examples/dev/manifest.csv").open(newline="", encoding="utf-8") as f:
        dev_rows = list(csv.DictReader(f))

    dices, bf1s = [], []
    for row in dev_rows:
        sid = Path(row["image"]).stem
        img_p = Path("examples/dev") / row["image"]
        msk_p = Path("examples/dev") / row["mask"]
        ref_p = Path("examples/dev/predictions") / f"{sid}.boundary.png"
        prob = predict(model, img_p, device="cpu")
        pred = prob >= 0.5
        save_boundary_png(prob, out_dir / f"{sid}.boundary.png")
        gt = load_mask(msk_p)
        m = boundary_metrics(pred, gt)
        ss = soft_sensing_readout(pred)
        dices.append(m["dice"])
        bf1s.append(m["bf1_at_2"])
        if ref_p.exists():
            ref = np.asarray(Image.open(ref_p).convert("L"), dtype=np.uint8) <= 127
            disagree = float(np.mean(pred != ref))
            assert disagree <= 0.001, f"Disagreement {disagree:.4f} > 0.001 on {sid}"
        print(f"  {sid}: Dice={m['dice']:.4f} | BF1@2={m['bf1_at_2']:.4f} | N={ss['N_pred']} | d32={ss['d32_pred']:.1f}px")

    print(f"[OK] Mean on 3 bundled examples: Dice={np.mean(dices):.4f} | BF1@2={np.mean(bf1s):.4f}")


if __name__ == "__main__":
    main()
