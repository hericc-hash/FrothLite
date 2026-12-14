"""Train the G3 configuration on paired original frames and boundary labels."""

import argparse
import copy
import csv
import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch

from .geometry import TrainingViews
from .infer import read_mask, read_rgb
from .losses import total_loss
from .model import FrothLite
from .photometric import online_photometric_jitter
from .ridge import batch_sample


def read_split(manifest, root):
    """Load only training and validation pairs. Reject video and frame leakage."""
    splits = {"train": [], "val": []}
    videos, frames, files = {}, set(), set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            split, group, frame = row["split"], row["video_group"], row["source_frame_id"]
            if split not in ("train", "val", "dev") or not group or not frame:
                raise ValueError(f"Invalid split entry for {frame}")
            if videos.setdefault(group, split) != split or frame in frames:
                raise ValueError(f"Repeated frame or overlapping videos: {frame}")
            frames.add(frame)
            if split == "dev":
                continue
            for key in ("image", "mask"):
                path = (root / row[key]).resolve()
                if not path.is_relative_to(root.resolve()) or not path.is_file():
                    raise ValueError(f"Missing file or invalid data root: {path}")
                if path in files:
                    raise ValueError(f"Repeated file: {path}")
                files.add(path)
                row[key] = path
            row["asset"] = frame
            if row.get("rng_bytes") and row.get("rng_crc32"):
                row["asset"] = (int(row["rng_bytes"]), int(row["rng_crc32"], 16))
            splits[split].append(row)
    if not all(splits.values()):
        raise ValueError("Training requires separate train and val video groups")
    return splits["train"], splits["val"]


def learning_rate(epoch):
    """Five-epoch warm-up followed by the original 120-epoch cosine schedule."""
    if epoch < 5:
        return 0.002 * epoch / 5
    progress = math.pi * (epoch - 5) / 115
    return 2e-5 + 0.5 * (0.002 - 2e-5) * (1 + math.cos(progress))


def optimizer_for(model):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 3e-4}, {"params": no_decay, "weight_decay": 0.0}],
        lr=0.002, betas=(0.9, 0.999), eps=1e-8,
    )


class ModelEMA:
    """Track floating parameters and buffers. Copy integer counters directly."""

    def __init__(self, model):
        self.module = copy.deepcopy(model).float().eval().requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(0.996, (1 + self.updates) / (10 + self.updates))
        for dest, src in zip(self.module.state_dict().values(), model.state_dict().values(),
                             strict=True):
            if dest.is_floating_point():
                dest.mul_(decay).add_(src.float(), alpha=1 - decay)
            else:
                dest.copy_(src)


@torch.inference_mode()
def validate(model, rows, device):
    """Mean per-frame soft Dice for checkpoint selection on the validation split."""
    model.eval()
    scores = []
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        x = torch.stack([read_rgb(r["image"]) for r in batch]).to(device)
        y = torch.from_numpy(np.stack([read_mask(r["mask"]) for r in batch])).to(device).float()
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        p = logits[:, 0].float().sigmoid()
        dice = (2 * (p * y).sum((1, 2)) + 0.001) / (
            p.sum((1, 2)) + y.sum((1, 2)) + 0.001
        )
        scores.extend(dice.cpu().tolist())
    return float(np.mean(scores))


def train_epoch(model, ema, optimizer, scaler, views, device, seed, epoch):
    model.train()
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(epoch)
    losses = []
    for sweep in range(6):
        for indices in views.batches(seed, epoch, sweep):
            image, target, valid = views.batch(indices, seed, epoch, sweep)
            samples = batch_sample(
                target.numpy() > 0.5, valid.numpy() > 0.5,
                [views.rows[i]["asset"] for i in indices], seed, (epoch - 1) * 6 + sweep + 1,
            )
            image, target, valid = (t.to(device) for t in (image, target, valid))
            image, _ = online_photometric_jitter(
                image, valid, "zinc", seed, epoch, sweep, indices, prob=0.5,
            )
            relations = torch.from_numpy(samples).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, sampled, _ = model.forward_train(image, relations[:, :4])
            loss, seg, rel = total_loss(logits, target, valid, sampled, relations[:, 4])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, sweep {sweep}")
            previous = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous:
                ema.update(model)
            losses.append([float(t.detach()) for t in (loss, seg, rel)])
    return np.mean(losses, axis=0)


def save_checkpoint(path, ema, epoch, score, config):
    temporary = path.with_suffix(".tmp")
    state = {key: t.cpu() for key, t in ema.module.state_dict().items()}
    torch.save(dict(model=state, epoch=epoch, val_soft_dice=score, config=config), temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root for paths in the CSV")
    parser.add_argument("--manifest", type=Path, default=Path("data/zinc_split.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=120, help="Stop after 1–120 epochs")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="New directory for this training run")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 120:
        parser.error("--epochs must lie in [1, 120]")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use a CUDA build of torch or select --device cpu")
    train, val = read_split(args.manifest, args.root)
    output = args.output or Path(f"outputs/G3-S{args.seed}")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Choose an empty output directory to protect existing runs: {output}")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = FrothLite().to(device)
    ema = ModelEMA(model)
    optimizer = optimizer_for(model)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    views = TrainingViews(train)
    config = dict(
        arm="G3", seed=args.seed, epochs=args.epochs, batch_size=8,
        train_frames=len(train), val_frames=len(val), steps=6 * math.ceil(len(train) / 8),
        geometry="d4_clean", optimizer="AdamW+Cosine+EMA", photo_prob=0.5,
        relation_weight=0.2, extra_base_loss=0.0,
        manifest_sha=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    )
    best = -1.0
    with (output / "history.csv").open("w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "lr", "loss", "dice_loss", "relation_ce", "val_soft_dice"])
        for epoch in range(1, args.epochs + 1):
            losses = train_epoch(model, ema, optimizer, scaler, views, device, args.seed, epoch)
            score = validate(ema.module, val, device)
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite validation Dice")
            if score > best:
                best = score
                save_checkpoint(output / "best_ema.pt", ema, epoch, score, config)
            writer.writerow([epoch, learning_rate(epoch), *losses, score])
            log.flush()
            print(f"Epoch {epoch:3d}  loss {losses[0]:.5f}  val {score:.6f}  best {best:.6f}")
    save_checkpoint(output / "final_ema.pt", ema, epoch, score, config)


if __name__ == "__main__":
    main()
