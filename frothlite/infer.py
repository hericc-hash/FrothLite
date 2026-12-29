"""Inference CLI and Python API for FrothLite v2 (HHLB-HW-C16) with 4-CC soft-sensing readout."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .metrics import soft_sensing_readout
from .model import HHLB_HW

DEFAULT_WEIGHTS = Path("weights/HHLB-HW-C16-S42/best_deploy.pt")
IMAGE_SIZE = 384


def load_model(weights_path: str | Path = DEFAULT_WEIGHTS, device: str = "cpu") -> HHLB_HW:
    """Load a FrothLite v2 (HHLB-HW-C16) checkpoint in eval mode."""
    state = torch.load(Path(weights_path), map_location="cpu", weights_only=False)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    base = int(state.get("base", 16)) if isinstance(state, dict) else 16
    up_mode = str(state.get("up_mode", "nearest")) if isinstance(state, dict) else "nearest"
    model = HHLB_HW(base=base, up_mode=up_mode)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def preprocess_image(image_path: str | Path, size: int = IMAGE_SIZE) -> tuple[np.ndarray, torch.Tensor]:
    """Resize RGB image to 384x384 (bilinear) and normalize to [0, 1]."""
    img = Image.open(image_path).convert("RGB").resize((size, size), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.uint8)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0)
    return rgb, tensor


@torch.no_grad()
def predict(
    model: HHLB_HW,
    image_path: str | Path,
    device: str = "cpu",
    amp: bool = False,
) -> np.ndarray:
    """Predict float32 boundary probability map of shape (384, 384) in [0, 1]."""
    _, x = preprocess_image(image_path)
    x = x.unsqueeze(0).to(device)
    use_amp = bool(amp and str(device).startswith("cuda"))
    with torch.amp.autocast("cuda", enabled=use_amp):
        logits = model(x)
    return torch.sigmoid(logits.float())[0, 0].cpu().numpy()


def save_boundary_png(prob: np.ndarray, out_path: Path, threshold: float = 0.5) -> None:
    """Save binary boundary mask (black boundary on white background)."""
    mask = (prob >= threshold)
    img_u8 = np.where(mask, 0, 255).astype(np.uint8)
    Image.fromarray(img_u8, mode="L").save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FrothLite v2 (HHLB-HW-C16) boundary inference.")
    parser.add_argument("input", type=Path, help="Input image file or directory of images")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Checkpoint path")
    parser.add_argument("--output", type=Path, default=Path("outputs/infer"), help="Output directory")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA FP16 autocast")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold")
    args = parser.parse_args()

    model = load_model(args.weights, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.input.is_dir():
        paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    else:
        paths = [args.input]

    for p in paths:
        prob = predict(model, p, device=args.device, amp=args.amp)
        np.save(args.output / f"{p.stem}.probability.npy", prob.astype(np.float32))
        save_boundary_png(prob, args.output / f"{p.stem}.boundary.png", threshold=args.threshold)
        ss = soft_sensing_readout(prob >= args.threshold)
        print(f"{p.name}: N_pred={ss['N_pred']} | d32={ss['d32_pred']:.2f} px | D50={ss['D50_pred']:.2f} px")


if __name__ == "__main__":
    main()
