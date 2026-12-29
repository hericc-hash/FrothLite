# FrothLite v2 (`HHLB-HW-C16`)

**A Hardware-Software Co-Designed Lightweight Boundary Segmentation Network for Industrial Flotation Froth Under Uneven Illumination**

Shiwen Xie, Yongfang Xie, He Zhao, and Yu Xia · School of Automation, Central South University

FrothLite v2 (`HHLB-HW-C16`) segments closed bubble boundaries in industrial flotation froth images and computes online 4-connected flotation soft-sensing indicators ($N$, $d_{32}$, $D_{50}$, BSD $W_1$) in real time on embedded hardware. Guided by official Rockchip RK3568 per-layer profiling (`RKNN_QUERY_PERF_DETAIL`), replacing four bilinear `Resize` operators (which consumed 56.6% of NPU time) with hardware-native `Nearest` upsampling halves NPU latency and frees budget to widen shallow full-rank layers to $C_0 = 16$. Paired with a training-only **2-px boundary-band unidirectional photometric consistency** loss under dual-view GIPT training (0 inference overhead), the deployed pure-convolutional model has **758,529 parameters (1.09 MB INT8)** and runs on a Rockchip RK3568 NPU at **54.13 ms (18.47 FPS) pure NPU** and **85.75 ms (11.66 FPS) end-to-end** including ARM preprocessing and 4-CC soft sensing.

[Quick start](#quick-start) · [Example predictions](#example-predictions) · [Weights & RKNN](#weights--rknn) · [Key results](#key-results) · [Evaluation](#evaluation) · [Training](#training) · [RK3568 deployment](#rk3568-deployment)

---

## Quick start

Use Python 3.10 or later. Run commands from the repository root so relative paths resolve to the bundled weights and examples:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
python -m pip install -r requirements.txt
python -m frothlite.verify
```

`frothlite.verify` checks the byte size and SHA-256 hash of all six PyTorch checkpoints and the RK3568 INT8 `.rknn` artifact in `weights/index.csv`, verifies the exact **758,529** parameter count, runs CPU inference on all three bundled examples using **Seed 42 Best EMA (epoch 43)**, and confirms agreement with the reference predictions.

### Predict a single image or directory (with 4-CC soft-sensing readout)

```bash
python -m frothlite.infer examples/dev/images/20200909100838_0000.jpg
python -m frothlite.infer examples/dev/images --weights weights/HHLB-HW-C16-S43/best_deploy.pt --output outputs/s43
```

Append `--device cuda --amp` for CUDA FP16 inference.

| Output | Meaning |
| --- | --- |
| `*.probability.npy` | Float32 boundary probabilities in `[0, 1]` on a `384 × 384` grid |
| `*.boundary.png` | Predicted boundaries in black (`p >= 0.5`) on white background |
| stdout | Online 4-connected flotation soft-sensing readout (`N_pred`, `d32`, `D50`) |

---

## Example predictions

Three original `512 × 512` frames from the Zinc56 development split evaluated on CPU (`weights/HHLB-HW-C16-S42/best_deploy.pt`, epoch 43):

| Original image | Reference boundary | Predicted boundary | Frame ID | Dice@384 | BF1@2 | $N_{\text{pred}}$ / $d_{32}$ |
| :---: | :---: | :---: | --- | ---: | ---: | ---: |
| [<img src="examples/dev/images/20200909100838_0000.jpg" width="155">](examples/dev/images/20200909100838_0000.jpg) | [<img src="examples/dev/masks/20200909100838_0000.jpg" width="155">](examples/dev/masks/20200909100838_0000.jpg) | [<img src="examples/dev/predictions/20200909100838_0000.boundary.png" width="155">](examples/dev/predictions/20200909100838_0000.boundary.png) | `20200909100838_0000` | 0.6058 | 0.9109 | 54 / 57.5 px |
| [<img src="examples/dev/images/20200909100838_0400.jpg" width="155">](examples/dev/images/20200909100838_0400.jpg) | [<img src="examples/dev/masks/20200909100838_0400.jpg" width="155">](examples/dev/masks/20200909100838_0400.jpg) | [<img src="examples/dev/predictions/20200909100838_0400.boundary.png" width="155">](examples/dev/predictions/20200909100838_0400.boundary.png) | `20200909100838_0400` | 0.5957 | 0.9260 | 46 / 75.3 px |
| [<img src="examples/dev/images/20200909102848_2160.jpg" width="155">](examples/dev/images/20200909102848_2160.jpg) | [<img src="examples/dev/masks/20200909102848_2160.jpg" width="155">](examples/dev/masks/20200909102848_2160.jpg) | [<img src="examples/dev/predictions/20200909102848_2160.boundary.png" width="155">](examples/dev/predictions/20200909102848_2160.boundary.png) | `20200909102848_2160` | 0.6310 | 0.9543 | 114 / 43.6 px |
| | | | **Mean** | **0.6108** | **0.9304** | — |

---

## Weights & RKNN

All checkpoints and the compiled RK3568 INT8 model are indexed with exact byte counts and SHA-256 digests in [`weights/index.csv`](weights/index.csv):

| Artifact | Seed | Epoch | Size | Notes |
| --- | ---: | ---: | ---: | --- |
| [`weights/HHLB-HW-C16-S42/best_deploy.pt`](weights/HHLB-HW-C16-S42/best_deploy.pt) | 42 | 43 | 2.97 MB | Default PyTorch checkpoint (Best EMA) |
| [`weights/HHLB-HW-C16-S42/final_deploy.pt`](weights/HHLB-HW-C16-S42/final_deploy.pt) | 42 | 120 | 2.97 MB | Epoch 120 Final EMA |
| [`weights/HHLB-HW-C16-S43/best_deploy.pt`](weights/HHLB-HW-C16-S43/best_deploy.pt) | 43 | 41 | 2.97 MB | Seed 43 Best EMA |
| [`weights/HHLB-HW-C16-S43/final_deploy.pt`](weights/HHLB-HW-C16-S43/final_deploy.pt) | 43 | 120 | 2.97 MB | Seed 43 Final EMA |
| [`weights/HHLB-HW-C16-S44/best_deploy.pt`](weights/HHLB-HW-C16-S44/best_deploy.pt) | 44 | 54 | 2.97 MB | Seed 44 Best EMA |
| [`weights/HHLB-HW-C16-S44/final_deploy.pt`](weights/HHLB-HW-C16-S44/final_deploy.pt) | 44 | 120 | 2.97 MB | Seed 44 Final EMA |
| [`weights/rk3568/HHLB_HW_C16_S42_best_int8.rknn`](weights/rk3568/HHLB_HW_C16_S42_best_int8.rknn) | 42 | 43 | 1.09 MB | RK3568 INT8 (56-frame calib., 0 CPU fallback) |

---

## Key results

All models below are trained from scratch under the exact same dual-view GIPT protocol across 3 seeds (42/43/44, Best EMA):

| Model (Fair GIPT) | Params | Clean Dice384 | 0.4× Dark Dice384 | Dark WBR@1 | Dark RE_N ↓ (Drift Δ) | Static Foam (Zero-Shot) | RK3568 Pure NPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FrothLite v2 (`HHLB-HW-C16`)** | **0.759M** | **61.01%** | **60.83%** | **76.61%** | **28.10% (+0.11 pp)** | **33.09% (#1)** | **54.13 ms (18.5 FPS)** |
| FrothLite v2-B3 (`C9 Bilinear`) | 0.242M | 60.48% | 60.19% | 72.80% | 38.36% (+4.78 pp) | 32.58% (#2) | 106.35 ms (9.4 FPS) |
| IsoWidth U-Net | 0.623M | 60.56% | 56.90% | 57.92% | 53.63% (+22.79 pp) | 30.35% (#6) | 106.0 ms (9.4 FPS) |
| MK-UNet (GIPT) | 0.294M | 61.33% | 57.06% | 51.79% | 71.79% (+22.30 pp) | 30.96% (#4) | 1,148.7 ms (0.87 FPS) |
| U-Net (GIPT) | 7.853M | 61.62% | 60.00% | 65.51% | 45.19% (+17.71 pp) | 31.56% (#3) | 252.2 ms (3.96 FPS) |
| UNet++ (GIPT) | 9.163M | 61.48% | 59.86% | 66.77% | 43.18% (+19.18 pp) | 30.94% (#5) | 711.7 ms (1.41 FPS) |

- **OreDataset (`test106`, 3 seeds):** `79.92 ± 0.08%` Dice@384, `95.67 ± 0.02%` BF1@2, `0.135` VI-Merge.
- **RK3568 1,000-frame E2E soft sensing:** `85.75 ms/frame` (**11.66 FPS** = 14.98 ms ARM resize + 55.78 ms NPU INT8 + 14.99 ms CPU 4-CC), `33.1–35.6 °C`, `+0.10 MB` RSS delta, `99.70%` clean / `99.45%` dark INT8 binary agreement.

---

## Evaluation

```bash
python -m frothlite.evaluate
python -m frothlite.evaluate --optical --output outputs/optical
python -m unittest discover -s tests -v
```

To evaluate the full 12-frame Zinc56 development split with authorized dataset files:

```bash
python -m frothlite.evaluate --manifest data/zinc_split.csv --root /path/to/zinc --optical --device cuda --amp --output outputs/dev12
```

---

## Training

```bash
python -m frothlite.train --manifest data/zinc_split.csv --root /path/to/zinc --seed 42 --device cuda
```

Default hyperparameters match the frozen FrothLite v2 protocol: `HHLB_HW(base=16, up_mode='nearest')`, 120 epochs × 6 sweeps/epoch, dual-view GIPT (`prob=1.0`), 2-px boundary-band unidirectional stop-gradient consistency (`w_prob=1.9581923190`, 20-epoch linear warmup), AdamW (`lr=2e-3 → 2e-5`, `wd=3e-4`), and ModelEMA.

---

## RK3568 deployment

```bash
# 1. Export static 384x384 ONNX
python deploy/export_onnx.py --weights weights/HHLB-HW-C16-S42/best_deploy.pt --output outputs/HHLB_HW_C16.onnx

# 2. Quantize to RK3568 INT8 (requires rknn-toolkit2 on x86_64 Linux)
python deploy/build_rknn_int8.py --onnx outputs/HHLB_HW_C16.onnx --calib-list /path/to/calib56.txt

# 3. Run on-board RK3568 E2E INT8 + 4-CC soft sensing (requires rknn-toolkit-lite2 on RK3568)
python deploy/rk3568_e2e_softsensing.py --rknn weights/rk3568/HHLB_HW_C16_S42_best_int8.rknn --image examples/dev/images/20200909100838_0000.jpg
```
