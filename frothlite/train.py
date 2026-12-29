"""Training script for FrothLite v2 (HHLB-HW-C16) with GIPT + 2-px boundary-band consistency."""

from __future__ import annotations

import argparse
import copy
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .losses import (
    DEFAULT_WARMUP_EPOCHS,
    DEFAULT_W_PROB_MAX,
    boundary_band_consistency_loss,
    boundary_band_mask,
    consistency_warmup_weight,
    soft_dice_loss,
)
from .model import HHLB_HW
from .photometric import online_photometric_jitter


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential moving average of model weights and floating-point BN buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 200.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device), alpha=1.0 - d)
            else:
                v.copy_(msd[k].to(v.device))


class FrothSplitDataset(Dataset):
    """Loads authorized RGB froth images and dark-boundary masks from a split manifest."""

    def __init__(self, rows: list[dict], root: Path, augment: bool = False, size: int = 384) -> None:
        self.rows = rows
        self.root = root
        self.augment = augment
        self.size = size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        sid = row.get("source_frame_id") or Path(row["image"]).stem
        img_p = self.root / row["image"] if "image" in row else self.root / "images" / f"{sid}.jpg"
        msk_p = self.root / row["mask"] if "mask" in row else self.root / "masks" / f"{sid}.jpg"

        img = Image.open(img_p).convert("RGB")
        msk = Image.open(msk_p).convert("L")
        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                msk = msk.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                msk = msk.transpose(Image.FLIP_TOP_BOTTOM)
            k = random.randint(0, 3)
            if k:
                img = img.rotate(90 * k)
                msk = msk.rotate(90 * k)

        img = img.resize((self.size, self.size), Image.BILINEAR)
        msk = msk.resize((self.size, self.size), Image.NEAREST)
        x = torch.from_numpy(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()).float().div_(255.0)
        y = torch.from_numpy((np.asarray(msk, dtype=np.uint8) <= 127).astype(np.float32)).unsqueeze(0)
        v = torch.ones_like(y)
        return x, y, v, idx


def train_one_step(
    model: HHLB_HW,
    optimizer: torch.optim.Optimizer,
    x_clean: torch.Tensor,
    y: torch.Tensor,
    v: torch.Tensor,
    indices: list[int],
    seed: int,
    epoch: int,
    sweep: int,
    w_prob: float,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """Execute one FrothLite v2 dual-view GIPT + 2-px boundary-band consistency step."""
    x_pert, _ = online_photometric_jitter(x_clean, v, "zinc56", seed, epoch, sweep, indices, prob=1.0)
    band = boundary_band_mask(y, v, radius_px=2.0)

    x_cat = torch.cat([x_clean, x_pert], dim=0)
    use_amp = scaler is not None and x_clean.is_cuda
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=use_amp):
        logits_cat = model(x_cat)
    b = x_clean.shape[0]
    logits_c, logits_p = logits_cat[:b], logits_cat[b:]
    l_seg = 0.5 * (soft_dice_loss(logits_c, y, v) + soft_dice_loss(logits_p, y, v))
    l_prob = boundary_band_consistency_loss(logits_c, logits_p, band)
    loss = l_seg + w_prob * l_prob

    if use_amp and scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
    return dict(loss=float(loss.item()), l_seg=float(l_seg.item()), l_prob=float(l_prob.item()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FrothLite v2 (HHLB-HW-C16).")
    parser.add_argument("--manifest", type=Path, default=Path("data/zinc_split.csv"))
    parser.add_argument("--root", type=Path, required=True, help="Dataset root containing images/ and masks/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--w-prob", type=float, default=DEFAULT_W_PROB_MAX)
    parser.add_argument("--warmup-epochs", type=int, default=DEFAULT_WARMUP_EPOCHS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    seed_all(args.seed)
    out_dir = args.output or Path(f"outputs/HHLB-HW-C16-S{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with args.manifest.open(newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    tr_rows = [r for r in all_rows if r["split"] == "train"]
    va_rows = [r for r in all_rows if r["split"] == "val"]

    tr_loader = DataLoader(FrothSplitDataset(tr_rows, args.root, augment=True), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(FrothSplitDataset(va_rows, args.root, augment=False), batch_size=4, shuffle=False)

    model = HHLB_HW(base=16, up_mode="nearest").to(args.device)
    ema = ModelEMA(model)
    decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 3e-4}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
    )
    scaler = torch.amp.GradScaler("cuda") if str(args.device).startswith("cuda") else None

    best_val = -1.0
    for ep in range(1, args.epochs + 1):
        # 5-epoch linear warmup + cosine decay to 2e-5
        if ep <= 5:
            lr = args.lr * (ep / 5.0)
        else:
            t = (ep - 5) / max(1, args.epochs - 5)
            lr = 2e-5 + 0.5 * (args.lr - 2e-5) * (1.0 + math.cos(math.pi * t))
        for g in opt.param_groups:
            g["lr"] = lr
        wp = consistency_warmup_weight(ep, args.w_prob, args.warmup_epochs)

        model.train()
        for sw in range(6):
            for x, y, v, idxs in tr_loader:
                x, y, v = x.to(args.device), y.to(args.device), v.to(args.device)
                train_one_step(model, opt, x, y, v, [int(i) for i in idxs], args.seed, ep, sw, wp, scaler)
                ema.update(model)

        ema.ema.eval()
        val_scores = []
        with torch.no_grad():
            for x, y, v, _ in va_loader:
                x, y, v = x.to(args.device), y.to(args.device), v.to(args.device)
                val_scores.append(1.0 - float(soft_dice_loss(ema.ema(x), y, v).item()))
        val_dice = float(np.mean(val_scores)) if val_scores else 0.0
        if val_dice > best_val:
            best_val = val_dice
            torch.save(
                {"model": ema.ema.state_dict(), "epoch": ep, "val_soft_dice": val_dice, "base": 16, "up_mode": "nearest"},
                out_dir / "best_deploy.pt",
            )
        if ep % 10 == 0 or ep == args.epochs:
            print(f"Epoch {ep:03d}/{args.epochs} | lr={lr:.5f} | w_prob={wp:.3f} | val_soft_dice={val_dice:.4f} (best={best_val:.4f})")

    torch.save(
        {"model": ema.ema.state_dict(), "epoch": args.epochs, "val_soft_dice": val_dice, "base": 16, "up_mode": "nearest"},
        out_dir / "final_deploy.pt",
    )
    print(f"Training complete. Checkpoints saved to {out_dir}")


if __name__ == "__main__":
    main()
