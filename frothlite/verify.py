"""Check every released checkpoint and run a small development-set regression."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .infer import DEFAULT_WEIGHTS, load_model, predict, read_mask, save_prediction


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_sha(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def hard_dice(prediction, reference):
    size = int(prediction.sum()) + int(reference.sum())
    return 2 * np.count_nonzero(prediction & reference) / size if size else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/verification"))
    args = parser.parse_args()
    checkpoints = read_csv(Path("weights/index.csv"))
    expected = {f"weights/G3-S{seed}/{kind}_ema.pt"
                for seed in (42, 43, 44) for kind in ("best", "final")}
    if len(checkpoints) != 6 or {r["path"] for r in checkpoints} != expected:
        raise ValueError("Invalid checkpoint inventory")
    for row in checkpoints:
        path = Path(row["path"])
        verify_sha(path, row["sha256"])
        model = load_model(path)
        if sum(p.numel() for p in model.parameters()) != 241684:
            raise ValueError("Model parameter count changed")
    print("6/6 checkpoints passed SHA-256 verification and strict loading.")
    root = Path("examples/dev")
    rows = read_csv(root / "manifest.csv")
    if len({r["source_frame_id"] for r in rows}) != 3 or len(rows) != 3:
        raise ValueError("Expected three distinct development samples")
    model = load_model(DEFAULT_WEIGHTS)
    scores = []
    print(f"CPU | {DEFAULT_WEIGHTS} | threshold 0.50")
    for row in rows:
        name = row["source_frame_id"]
        if row["split"] != "dev":
            raise ValueError(f"Unexpected split for {name}")
        for key in ("image", "mask"):
            verify_sha(root / row[key], row[key + "_sha256"])
        probability = predict(model, root / row["image"])
        prediction = probability >= 0.5
        target = read_mask(root / row["mask"])
        score = hard_dice(prediction, target)
        scores.append(score)
        with Image.open(root / "predictions" / f"{name}.boundary.png") as im:
            expected_mask = np.asarray(im.convert("L")) <= 127
        # Allow a small number of near-threshold flips on other CPU backends.
        if expected_mask.shape != prediction.shape or (prediction != expected_mask).mean() > 0.001:
            raise RuntimeError(f"Regression mismatch for {name}")
        print(f"{name}  Dice {score:.6f}")
        save_prediction(probability, args.output, name)
    print(f"Mean Dice on three development examples: {np.mean(scores):.6f}")


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    main()
