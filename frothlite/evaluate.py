"""Evaluation CLI for FrothLite v2 across clean / 7-regime optical views and 4-CC soft sensing."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .infer import DEFAULT_WEIGHTS, IMAGE_SIZE, load_model, preprocess_image
from .metrics import boundary_metrics, soft_sensing_metrics, topology_vi, weak_wall_recall
from .photometric import CONDITIONS, optical_view


def load_mask(mask_path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    m = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
    return np.asarray(m, dtype=np.uint8) <= 127


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FrothLite v2 on dev split.")
    parser.add_argument("--manifest", type=Path, default=Path("examples/dev/manifest.csv"))
    parser.add_argument("--root", type=Path, default=Path("examples/dev"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--optical", action="store_true", help="Evaluate all 7 optical regimes")
    args = parser.parse_args()

    model = load_model(args.weights, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    conds = CONDITIONS if args.optical else {"clean": 1}

    with args.manifest.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("split", "dev") in ("dev", "test")]

    results = []
    use_amp = bool(args.amp and str(args.device).startswith("cuda"))
    with torch.no_grad():
        for row in rows:
            sid = row.get("source_frame_id") or Path(row["image"]).stem
            img_p = args.root / row["image"] if "image" in row else args.root / "images" / f"{sid}.jpg"
            msk_p = args.root / row["mask"] if "mask" in row else args.root / "masks" / f"{sid}.jpg"
            rgb, x = preprocess_image(img_p)
            gt = load_mask(msk_p)
            for cond, reps in conds.items():
                for rep in range(reps):
                    vx = optical_view(x, sid, cond, rep).unsqueeze(0).to(args.device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        prob = torch.sigmoid(model(vx).float())[0, 0].cpu().numpy()
                    pred = prob >= 0.5
                    bm = boundary_metrics(pred, gt)
                    wm = weak_wall_recall(rgb, pred, gt)
                    tm = topology_vi(pred, gt)
                    sm = soft_sensing_metrics(pred, gt)
                    results.append(dict(source_frame_id=sid, condition=cond, rep=rep, **bm, **wm, **tm, **sm))

    out_csv = args.output / "metrics_per_image.csv"
    if results:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        for cond in conds:
            sub = [r for r in results if r["condition"] == cond]
            print(
                f"[{cond:18s}] Dice={np.mean([r['dice'] for r in sub])*100:.2f}% | "
                f"BF1@2={np.mean([r['bf1_at_2'] for r in sub])*100:.2f}% | "
                f"WBR@1={np.mean([r['weak_br_at_1'] for r in sub])*100:.2f}% | "
                f"VIM={np.mean([r['vi_merge'] for r in sub]):.3f} | "
                f"RE_N={np.nanmean([r['RE_N'] for r in sub])*100:.2f}%"
            )
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
