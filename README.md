# FrothLite

**Structure-Aware and Illumination-Robust Ultra-Lightweight Boundary Segmentation for Industrial Froth Flotation Monitoring**

He Zhao, Yu Xia, Shiwen Xie and Yongfang Xie · Central South University

FrothLite predicts the thin boundaries between bubbles in an RGB flotation image. Its HHLB encoder–decoder produces full-resolution features. A shared relation head compares pairs of pixels in four directions and adds a bounded correction to the base boundary logit. The deployed model has **241,684 parameters** and uses **1.660 GMACs** per 384 × 384 input, counting convolution and linear operations.

[Quick start](#quick-start) · [Example predictions](#example-predictions) · [Weights](#weights) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Training](#training) · [Data availability](#data-availability)

## Quick start

Use Python 3.10 or later. Run commands from the repository root so relative paths resolve to the included weights and examples. Create a virtual environment before installing the dependencies.

~~~bash
python -m venv .venv
~~~

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux and macOS. Then run

~~~bash
python -m pip install -r requirements.txt
python -m frothlite.verify
~~~

The check verifies the SHA-256 hashes and model keys for all six checkpoints, checks all three input–label pairs, then runs **seed 42, best EMA, epoch 79** on CPU. It compares each thresholded prediction with the bundled PNG and saves the new outputs in `outputs/verification/`. It allows up to 0.1% pixel disagreement per frame for numerical differences between CPU backends.

### Predict a single image or a directory

~~~bash
python -m frothlite.infer examples/dev/images/20200909100838_0000.jpg
python -m frothlite.infer examples/dev/images --weights weights/G3-S43/best_ema.pt --output outputs/s43
~~~

For CUDA mixed precision, install a CUDA-enabled PyTorch build and append `--device cuda --amp`. The default is CPU FP32. No external model download is needed.

| Output | Meaning |
| --- | --- |
| `*.probability.npy` | Float32 boundary probabilities in [0, 1] on a 384 × 384 grid |
| `*.boundary.png` | Predicted boundaries in black where the probability is at least 0.5, with white background |

RGB inputs are resized with bilinear interpolation and divided by 255. Reference masks are resized with nearest-neighbor interpolation. Grayscale values at or below 127 mark boundaries. The binary output does not guarantee closed contours.

## Example predictions

These three original 512 × 512 frames come from two videos in the 12-frame zinc development split. The table shows the CPU predictions at 384 × 384. Click a thumbnail to inspect the corresponding file.

| Original image | Reference boundary | Predicted boundary | Frame ID | Dice | BF1@2 |
| :---: | :---: | :---: | --- | ---: | ---: |
| [<img src="examples/dev/images/20200909100838_0000.jpg" width="165" alt="Froth 20200909100838_0000">](examples/dev/images/20200909100838_0000.jpg) | [<img src="examples/dev/masks/20200909100838_0000.jpg" width="165" alt="Reference 20200909100838_0000">](examples/dev/masks/20200909100838_0000.jpg) | [<img src="examples/dev/predictions/20200909100838_0000.boundary.png" width="165" alt="Prediction 20200909100838_0000">](examples/dev/predictions/20200909100838_0000.boundary.png) | `20200909100838_0000` | 0.610089 | 0.920394 |
| [<img src="examples/dev/images/20200909100838_0400.jpg" width="165" alt="Froth 20200909100838_0400">](examples/dev/images/20200909100838_0400.jpg) | [<img src="examples/dev/masks/20200909100838_0400.jpg" width="165" alt="Reference 20200909100838_0400">](examples/dev/masks/20200909100838_0400.jpg) | [<img src="examples/dev/predictions/20200909100838_0400.boundary.png" width="165" alt="Prediction 20200909100838_0400">](examples/dev/predictions/20200909100838_0400.boundary.png) | `20200909100838_0400` | 0.599425 | 0.929742 |
| [<img src="examples/dev/images/20200909102848_2160.jpg" width="165" alt="Froth 20200909102848_2160">](examples/dev/images/20200909102848_2160.jpg) | [<img src="examples/dev/masks/20200909102848_2160.jpg" width="165" alt="Reference 20200909102848_2160">](examples/dev/masks/20200909102848_2160.jpg) | [<img src="examples/dev/predictions/20200909102848_2160.boundary.png" width="165" alt="Prediction 20200909102848_2160">](examples/dev/predictions/20200909102848_2160.boundary.png) | `20200909102848_2160` | 0.616767 | 0.939872 |
| | | | **Mean** | **0.608760** | **0.930003** |

The mean is a local installation check on three examples. The paper evaluates larger splits with CUDA FP16 autocast. The sample mean should not be reported as a benchmark result. BF1@2 matches boundary pixels within a Euclidean distance of two pixels on the evaluation grid.

## Weights

The [checkpoint index](weights/index.csv) lists the byte counts and SHA-256 hashes of the six original G3 checkpoints. Each file contains the EMA model state, epoch and training configuration. The best checkpoint also stores the mean validation soft Dice used for model selection. The final checkpoint comes from epoch 120.

| Seed | Best EMA | Validation soft Dice | Final EMA |
| ---: | --- | ---: | --- |
| 42 | [Epoch 79](weights/G3-S42/best_ema.pt) | 0.606522 | [Epoch 120](weights/G3-S42/final_ema.pt) |
| 43 | [Epoch 62](weights/G3-S43/best_ema.pt) | 0.602190 | [Epoch 120](weights/G3-S43/final_ema.pt) |
| 44 | [Epoch 70](weights/G3-S44/best_ema.pt) | 0.604266 | [Epoch 120](weights/G3-S44/final_ema.pt) |

The default checkpoint matches the sample used in the architecture figure. These checkpoints support inference and evaluation. They contain no optimizer state.

## Architecture

[![FrothLite backbone, four-direction relation head, building blocks and training supervision](docs/architecture.png)](docs/architecture.png)

- [HHLB and relation head](frothlite/model.py) use full convolutions at high resolution and grouped convolutions in the deeper blocks. The relation branch adds 168 parameters. Its four anchor offsets are 4 pixels along the horizontal, vertical and two diagonal directions.
- [Ridge-TA](frothlite/ridge.py) assigns SEP, SAME or NEUTRAL training labels using the reference mask, local wall deletion and a guard against joining a third region.
- [GIPT](frothlite/photometric.py) applies one of three photometric transforms with probability 0.5 per training image. Inference needs only RGB input.

~~~python
from frothlite.infer import load_model, predict

model = load_model("weights/G3-S42/best_ema.pt")
probability = predict(model, "examples/dev/images/20200909100838_0000.jpg")
print(probability.shape)  # (384, 384)
~~~

For tensor inputs, `model(x)` returns fused logits with shape `[B, 1, H, W]`. Use `model.diagnostic(x)` to inspect `base`, `delta`, `final` and `relation_logits`. The latter has shape `[B, 4, 3, H, W]`. Apply softmax along dimension 2 to obtain class probabilities. The valid-direction mask excludes out-of-image anchors.

## Evaluation

~~~bash
python -m frothlite.evaluate
python -m frothlite.evaluate --optical --output outputs/optical
python -m unittest discover -s tests -v
~~~

The [evaluation script](frothlite/evaluate.py) reads only rows marked `dev`. It writes per-frame scores at 384 and 256 pixels, topology diagnostics, recall stratified by boundary strength and a breakdown of the relation correction. The 256-pixel evaluation downsamples the probability map before thresholding. The optional optical test adds seven conditions, including the clean view, for ten evaluations per image. Choose an empty output directory for each run.

To evaluate the original 12 development frames with separately supplied data, use the following command with the dataset root replacing `/path/to/zinc`.

~~~bash
python -m frothlite.evaluate --manifest data/zinc_split.csv --root /path/to/zinc --device cuda --amp --output outputs/dev12
~~~

## Training

The [split manifest](data/zinc_split.csv) lists **56 training**, **4 validation** and **12 development** frames. Videos are disjoint across splits. The historical split called `test` is named `dev` here to distinguish development evaluation from blind testing. The bundled three examples cannot be used by the training command.

Place authorized original frames in `images/` and the matching dark-boundary labels in `masks/` under the data root. Keep the original filenames. Then run

~~~bash
python -m frothlite.train --root /path/to/zinc --seed 42 --device cuda
~~~

Repeat with seeds 43 and 44 for the other runs. The default output directory is `outputs/G3-S42/` for seed 42 and contains `history.csv`, `best_ema.pt` and `final_ema.pt`. To check a shorter run, add `--epochs 1` and choose a separate `--output` directory.

| Setting | G3 protocol |
| --- | --- |
| Sampling | Six sweeps per epoch, video-interleaved batches of eight, 42 steps per epoch on the original split |
| Geometry | D4 transform before resizing, optional rotation up to 15° and a validity mask |
| Objective | Masked soft Dice loss + 0.2 × class-balanced relation cross-entropy |
| Optimizer | AdamW with weight decay 0.0003 on multidimensional weights |
| Schedule | 120 epochs, five-epoch warm-up to 0.002, then cosine decay to 0.00002 |
| Model selection | Highest mean per-frame validation soft Dice on EMA weights |

For custom data, pass `--manifest your_split.csv` with columns `source_frame_id,video_group,split,image,mask`. Use one row per original frame, unique IDs, disjoint video groups and paths relative to `--root`. Use `train` and `val` for training and model selection. Optional `dev` rows are reserved for evaluation. The extra `rng_bytes` and `rng_crc32` columns in the supplied training split reproduce the historical sampling seeds without storing server paths. Omit these columns for new data.

This package reorganizes the frozen G3 implementation for standalone use. It computes Ridge-TA targets on demand and does not require a cache from another experiment. Hardware and library versions may affect training numerics. The CPU verification environment used Python 3.12, PyTorch 2.14, NumPy 2.5, SciPy 1.18 and Pillow 12.3.

## Data availability

The full industrial zinc flotation dataset is available from the corresponding author, Shiwen Xie, upon reasonable academic request. This package includes only three development images with matching reference masks and predictions for verification. The [sample manifest](examples/dev/manifest.csv) records their source IDs and hashes. The full data, blind-test material and third-party comparison models are excluded.

Please obtain authorization from the rights holders before redistributing the code, checkpoints or industrial imagery. No open-source or dataset license is granted by this repository.
