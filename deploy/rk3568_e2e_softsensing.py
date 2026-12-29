#!/usr/bin/env python3
"""On-board Rockchip RK3568 end-to-end INT8 inference + 4-CC flotation soft-sensing readout.

Runs on KickPi K1 / RK3568 (rknn-toolkit-lite2 + OpenCV/PIL + NumPy):
  224x224 -> 384x384 resize (~15.0 ms) + NPU INT8 (~55.8 ms) + CPU 4-CC soft-sensing (~15.0 ms)
  = ~85.8 ms/frame (11.66 FPS end-to-end).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def soft_sensing_cv2(boundary_u8: np.ndarray, min_area: int = 10) -> tuple[int, float, float]:
    """Fast ARM CPU 4-connected bubble extraction excluding border-touching regions."""
    interior = (boundary_u8 == 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    if num_labels <= 1:
        return 0, float("nan"), float("nan")
    h, w = interior.shape
    border = set(np.unique(labels[0, :]).tolist())
    border.update(np.unique(labels[h - 1, :]).tolist())
    border.update(np.unique(labels[:, 0]).tolist())
    border.update(np.unique(labels[:, w - 1]).tolist())
    areas = []
    for idx in range(1, num_labels):
        if idx in border:
            continue
        a = int(stats[idx, cv2.CC_STAT_AREA])
        if a >= min_area:
            areas.append(a)
    if not areas:
        return 0, float("nan"), float("nan")
    d = 2.0 * np.sqrt(np.asarray(areas, dtype=np.float64) / np.pi)
    d32 = float(np.sum(d ** 3) / np.sum(d ** 2))
    d50 = float(np.median(d))
    return len(areas), d32, d50


def main() -> None:
    parser = argparse.ArgumentParser(description="RK3568 on-board E2E INT8 + 4-CC soft-sensing benchmark.")
    parser.add_argument("--rknn", type=Path, default=Path("weights/rk3568/HHLB_HW_C16_S42_best_int8.rknn"))
    parser.add_argument("--image", type=Path, required=True, help="Input RGB froth image")
    parser.add_argument("--frames", type=int, default=200, help="Number of timed frames")
    args = parser.parse_args()

    from rknnlite.api import RKNNLite

    rknn = RKNNLite()
    assert rknn.load_rknn(str(args.rknn)) == 0
    assert rknn.init_runtime() == 0

    bgr = cv2.imread(str(args.image))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Warmup
    inp = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_LINEAR)[None, ...]
    for _ in range(20):
        rknn.inference(inputs=[inp])

    t_pre, t_npu, t_cpu = [], [], []
    last_ss = (0, 0.0, 0.0)
    for _ in range(args.frames):
        t0 = time.perf_counter()
        inp = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_LINEAR)[None, ...]
        t1 = time.perf_counter()
        out = rknn.inference(inputs=[inp])[0][0, 0]
        t2 = time.perf_counter()
        boundary = (out >= 0.0).astype(np.uint8)  # logit >= 0 <=> prob >= 0.5
        last_ss = soft_sensing_cv2(boundary)
        t3 = time.perf_counter()
        t_pre.append((t1 - t0) * 1000.0)
        t_npu.append((t2 - t1) * 1000.0)
        t_cpu.append((t3 - t2) * 1000.0)

    rknn.release()
    e2e = np.mean(t_pre) + np.mean(t_npu) + np.mean(t_cpu)
    print(
        f"RK3568 E2E ({args.frames}f): Pre={np.mean(t_pre):.2f} ms | NPU={np.mean(t_npu):.2f} ms | "
        f"CPU_4CC={np.mean(t_cpu):.2f} ms | Total={e2e:.2f} ms ({1000.0/e2e:.2f} FPS) | "
        f"N={last_ss[0]}, d32={last_ss[1]:.1f}px, D50={last_ss[2]:.1f}px"
    )


if __name__ == "__main__":
    main()
