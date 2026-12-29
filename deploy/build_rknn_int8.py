#!/usr/bin/env python3
"""Convert static 384x384 HHLB-HW-C16 ONNX model to Rockchip RK3568 RKNN INT8.

Requires rknn-toolkit2 (v2.5.0 recommended) on an x86_64 Linux host.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RK3568 INT8 RKNN model from HHLB-HW-C16 ONNX.")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to exported ONNX model")
    parser.add_argument("--calib-list", type=Path, required=True, help="Text file listing calibration images (e.g. 56 train frames)")
    parser.add_argument("--output", type=Path, default=Path("weights/rk3568/HHLB_HW_C16_S42_best_int8.rknn"))
    args = parser.parse_args()

    from rknn.api import RKNN  # imported lazily so host without rknn-toolkit2 can import repo

    rknn = RKNN(verbose=False)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="rk3568",
        quantized_dtype="asymmetric_quantized-8",
        optimization_level=3,
    )
    assert rknn.load_onnx(model=str(args.onnx)) == 0
    assert rknn.build(do_quantization=True, dataset=str(args.calib_list)) == 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assert rknn.export_rknn(str(args.output)) == 0
    rknn.release()
    print(f"Built RK3568 INT8 RKNN ({args.output.stat().st_size / (1024 * 1024):.2f} MB) -> {args.output}")


if __name__ == "__main__":
    main()
