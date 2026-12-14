"""Evaluate clean development frames and optional photometric stress conditions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .infer import DEFAULT_WEIGHTS, load_model, read_mask, read_rgb
from .metrics import distance_bins, metrics, topology, weak_scores
from .photometric import CONDITIONS, optical_view


def write_csv(path, records):
    if not records:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def grids(logits):
    """Threshold only after resizing continuous probabilities to each grid."""
    probability = logits.float().sigmoid()
    small = F.interpolate(probability, size=(256, 256), mode="bilinear", align_corners=False)
    return {384: probability[0, 0].cpu().numpy(), 256: small[0, 0].cpu().numpy()}


@torch.inference_mode()
def evaluate(model, root, rows, output, amp=False, optical=False):
    device = next(model.parameters()).device
    per_image, regions, weak, corrections, stress = [], [], [], [], []
    for row in rows:
        frame = row["source_frame_id"]
        x = read_rgb(root / row["image"])
        rgb = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        truth = {n: read_mask(root / row["mask"], (n, n)) for n in (384, 256)}
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            diagnostic = model.diagnostic(x[None].to(device))
        probabilities = grids(diagnostic["final"])
        if not np.isfinite(probabilities[384]).all():
            raise FloatingPointError(f"Non-finite prediction for {frame}")
        for size, p in probabilities.items():
            y = truth[size]
            pred = p >= 0.5
            soft = float((2 * (p * y).sum() + 0.001) / (p.sum() + y.sum() + 0.001))
            per_image.append(dict(
                source_frame_id=frame, grid=size, **metrics(pred, y), soft_dice=soft,
                pred_fraction=float(pred.mean()), gt_fraction=float(y.mean()),
                **distance_bins(pred, y),
            ))
        final = probabilities[384] >= 0.5
        base = diagnostic["base"][0, 0].float().sigmoid().cpu().numpy() >= 0.5
        y = truth[384]
        regions.append(dict(source_frame_id=frame, **topology(final, y)))
        weak.extend(dict(source_frame_id=frame, **r) for r in weak_scores(rgb, final, y))
        corrections.append(dict(
            source_frame_id=frame, bypass_dice384=metrics(base, y)["dice"],
            final_dice384=metrics(final, y)["dice"],
            recovered_true=int((~base & final & y).sum()),
            new_false_boundary=int((~base & final & ~y).sum()),
            removed_false_boundary=int((base & ~final & ~y).sum()),
            lost_true_boundary=int((base & ~final & y).sum()),
        ))
        if optical:
            for condition, count in CONDITIONS.items():
                for rep in range(count):
                    if condition == "clean":
                        results = probabilities
                    else:
                        view = optical_view(x, frame, condition, rep)
                        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                            results = grids(model(view[None].to(device)))
                    high = results[384] >= 0.5
                    low_metrics = metrics(results[256] >= 0.5, truth[256])
                    stress.append(dict(
                        source_frame_id=frame, condition=condition, rep=rep,
                        dice256=low_metrics["dice"], bf1_at_2_256=low_metrics["bf1_at_2"],
                        dice384=metrics(high, y)["dice"], vi_merge384=topology(high, y)["vi_merge"],
                    ))
    write_csv(output / "per_image_metrics.csv", per_image)
    write_csv(output / "topology_results.csv", regions)
    write_csv(output / "weak_boundary_stratified.csv", weak)
    write_csv(output / "correction_diagnostics.csv", corrections)
    write_csv(output / "optical_robustness_summary.csv", stress)
    for grid in (384, 256):
        records = [r for r in per_image if r["grid"] == grid]
        dice = np.mean([r["dice"] for r in records])
        bf1 = np.mean([r["bf1_at_2"] for r in records])
        print(f"{len(records)} images | {grid} px | Dice {dice:.6f} | BF1@2 {bf1:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--root", type=Path, default=Path("examples/dev"))
    parser.add_argument("--manifest", type=Path, default=Path("examples/dev/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--amp", action="store_true", help="Use CUDA FP16 autocast")
    parser.add_argument("--optical", action="store_true", help="Also run illumination stress tests")
    args = parser.parse_args()
    if args.amp and args.device != "cuda":
        parser.error("--amp requires --device cuda")
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == "dev"]
    if not rows or len({row["source_frame_id"] for row in rows}) != len(rows):
        parser.error("The manifest must contain distinct development frames")
    model = load_model(args.weights, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Specify an empty --output directory to keep checkpoint results separate")
    print(f"Evaluating {args.weights} on {args.device}, FP16 autocast = {args.amp}")
    evaluate(model, args.root, rows, args.output, args.amp, args.optical)


if __name__ == "__main__":
    main()
