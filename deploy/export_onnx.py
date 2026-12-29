#!/usr/bin/env python3
"""Export FrothLite v2 (HHLB-HW-C16) PyTorch checkpoint to static 384x384 ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from frothlite.infer import DEFAULT_WEIGHTS, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HHLB-HW-C16 to static ONNX (opset 12).")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("outputs/HHLB_HW_C16.onnx"))
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    model = load_model(args.weights, device="cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 384, 384, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        opset_version=args.opset,
        input_names=["input"],
        output_names=["logits"],
        do_constant_folding=True,
    )
    print(f"Exported static ONNX ({model.count_parameters():,} params) -> {args.output}")


if __name__ == "__main__":
    main()
