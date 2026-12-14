"""Run the frozen model on one image or a directory of images."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import FrothLite

SIZE = (384, 384)
DEFAULT_WEIGHTS = Path("weights/G3-S42/best_ema.pt")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def read_rgb(path):
    """Return a float32 RGB tensor with shape (3, 384, 384)."""
    with Image.open(path) as raw:
        rgb = raw.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
        pixels = np.array(rgb, dtype=np.float32) / 255
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


def read_mask(path, size=SIZE):
    """Return a boolean mask. Dark reference pixels represent boundaries."""
    with Image.open(path) as raw:
        mask = raw.convert("L").resize(size, Image.Resampling.NEAREST)
        return np.asarray(mask) <= 127


def load_model(weights=DEFAULT_WEIGHTS, device="cpu"):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = FrothLite()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, image, amp=False):
    x = read_rgb(image).unsqueeze(0).to(next(model.parameters()).device)
    if amp and not x.is_cuda:
        raise ValueError("FP16 autocast requires a CUDA device")
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        logits = model(x)
    p = logits.float().sigmoid()[0, 0].cpu().numpy()
    if p.shape != SIZE or not np.isfinite(p).all():
        raise RuntimeError(f"Invalid prediction for {image}")
    return p


def save_prediction(probability, folder, stem):
    """Preserve the full probability map and use reference polarity for the PNG."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder / f"{stem}.probability.npy", probability, allow_pickle=False)
    binary = np.where(probability >= 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(binary).save(folder / f"{stem}.boundary.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Image path or a flat image directory")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--amp", action="store_true", help="Use CUDA FP16 autocast")
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions"))
    args = parser.parse_args()
    if args.input.is_dir():
        files = sorted(f for f in args.input.iterdir()
                       if f.is_file() and f.suffix.lower() in EXTENSIONS)
    else:
        files = [args.input] if args.input.is_file() else []
    if not files:
        parser.error(f"No input images found under {args.input}")
    if len({f.stem.casefold() for f in files}) != len(files):
        parser.error("Duplicate image stems would overwrite output files")
    model = load_model(args.weights, args.device)
    for path in files:
        save_prediction(predict(model, path, args.amp), args.output, path.stem)
        print(f"{path.name} -> {args.output / path.stem}.boundary.png")


if __name__ == "__main__":
    main()
