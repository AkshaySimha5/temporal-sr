# temporal-sr

A from-scratch temporal super-resolution pipeline inspired by modern real-time reconstruction techniques (e.g., NVIDIA DLSS), built progressively in Python/NumPy before porting inference to C++20, SIMD, and CUDA.

## Current Status: Phase 3 Complete

* **Phase 1 (Complete):** Deterministic synthetic video-generation and degradation pipeline, exact backward motion vectors with disocclusion validity masks, spatial upscaling baselines, quality metrics, and visualization utilities—strictly in pure NumPy.
* **Phase 2 (Complete):** From-scratch NumPy neural network engine (`im2col` `Conv2D`, `PixelShuffle`, `LeakyReLU`, `MSELoss`, `CharbonnierLoss`, `Adam`), numerical gradient verification, and a residual Single-Image Super-Resolution (`SISRNet`) baseline. See **[Phase 2 Report & Visualizations](docs/phase2.md)**.
* **Phase 3 (Complete):** Analytical temporal super-resolution: jitter-corrected upscaling, backward motion reprojection, and history accumulation with disocclusion masking, neighbourhood clamping, and sample confidence, plus temporal stability metrics. See **[Phase 3 Report & Visualizations](docs/phase3.md)**.

## Project Structure

```text
temporal-sr/
├── pyproject.toml
├── docs/
│   ├── phase2.md                      # Phase 2 architecture, benchmarks, and plots
│   └── phase3.md                      # Phase 3 temporal methods, benchmarks, and findings
├── benchmarks/
│   ├── phase1/                        # Saved Phase 1 visual inspection plots
│   ├── phase2/                        # Saved Phase 2 training, residual, and activation plots
│   └── phase3/                        # Saved Phase 3 comparison and per-frame PSNR plots
├── python/temporal_sr/
│   ├── data/
│   │   ├── config.py                  # Scene, Degradation, and Dataset dataclasses
│   │   ├── dataset.py                 # .npz generation, serialization, and validation
│   │   ├── scenes/moving_shapes.py    # Configurable square, circle, gradient, checkerboard
│   │   ├── motion/flow.py             # Exact backward flow (-vx, -vy) & validity masks
│   │   └── degradation/downsample.py  # Halton jitter + Box & Gaussian downsampling
│   ├── baseline/
│   │   ├── nearest.py                 # Pure NumPy nearest-neighbor upscaler
│   │   ├── bilinear.py                # Pure NumPy vectorized bilinear upscaler
│   │   └── bicubic.py                 # Pure NumPy separable Catmull-Rom bicubic upscaler
│   ├── nn/
│   │   ├── layers/conv2d.py           # im2col/col2im Conv2D with manual backprop
│   │   ├── layers/pixel_shuffle.py    # Sub-pixel upsampling layer
│   │   ├── activations.py             # LeakyReLU
│   │   ├── losses.py                  # CharbonnierLoss and MSELoss
│   │   ├── optimizers.py              # Adam optimizer
│   │   └── sisr.py                    # Residual SISRNet (Bicubic skip + PixelShuffle)
│   ├── temporal/
│   │   ├── unjitter.py                # Jitter-corrected bicubic & sample confidence
│   │   ├── warp.py                    # Backward motion reprojection (bilinear/bicubic)
│   │   ├── accumulation.py            # Streaming history accumulation & clamping
│   │   └── presets.py                 # Benchmarked accumulator settings
│   ├── training/
│   │   └── trainer.py                 # Patch sampler, training loop, and decoupled evaluator
│   ├── metrics/
│   │   ├── image_quality.py           # Pure NumPy PSNR & SSIM ([0, 1] range)
│   │   └── temporal_quality.py        # Flicker, warping error, and disocclusion error
│   ├── visualizations/
│   │   ├── frames.py                  # Side-by-side reconstructions & motion quiver plots
│   │   ├── sequences.py               # Subpixel Halton jitter scatter plots
│   │   ├── nn_viz.py                  # Training loss, error heatmaps, and layer activations
│   │   └── temporal_viz.py            # Per-frame PSNR and temporal comparison plots
│   └── experiments/
│       ├── inspect_phase1.py          # Generates benchmarks/phase1/*.png
│       ├── inspect_phase2.py          # Generates benchmarks/phase2/*.png
│       ├── inspect_phase3.py          # Generates benchmarks/phase3/*.png
│       ├── benchmark_temporal.py      # Benchmarks temporal methods on both backgrounds
│       └── train_sisr.py              # Trains SISRNet and benchmarks vs. spatial baselines
└── tests/python/                      # Deterministic pytest unit, gradient, and benchmark tests
```

## Core Conventions

* **Tensor Layout:** `CHW` (`[C, H, W]` per frame, `[T, C, H, W]` per sequence) in `float32`, values in `[0.0, 1.0]`.
* **Backward Motion Vectors (`[T, 2, H, W]`):** `previous(x + dx, y + dy) = current(x, y)`. An object translating by `(vx, vy)` has backward flow `(-vx, -vy)`. Frame `0`, out-of-bounds origins, and disoccluded pixels are marked `False` in `valid_mask`.
* **Subpixel Sampling Jitter (`[T, 2]`):** Deterministic Halton `(2, 3)` offsets in **LR pixel units** `[-0.5, 0.5)`, applied to the HR sampling grid as `(jx * scale, jy * scale)` during LR image formation.
* **Pixel-Center Alignment:** `x_src = (x_dst + 0.5) / scale - 0.5` (`align_corners=False`).

## Benchmarks (128x128 HR -> 64x64 LR, 5 Held-Out Frames, 2x Scale)

### Phase 1 Spatial Baselines (Reconstruction Latency Decoupled from Metrics)

| Degradation Config | Method | PSNR (dB) | SSIM | Recon ms/frame |
| :--- | :--- | :---: | :---: | :---: |
| `box_no_jitter` | Nearest | 34.79 | 0.9555 | 0.085 |
| `box_no_jitter` | Bilinear | 36.45 | 0.9874 | 1.114 |
| `box_no_jitter` | Bicubic | 37.34 | 0.9900 | 0.374 |
| `box_halton_jitter` | Nearest | 33.12 | 0.9460 | 0.107 |
| `box_halton_jitter` | Bilinear | 34.27 | 0.9774 | 1.121 |
| `box_halton_jitter` | Bicubic | 34.73 | 0.9799 | 0.365 |
| `gaussian_halton_jitter` (sigma=1.0, k=5) | Nearest | 32.87 | 0.9445 | 0.079 |
| `gaussian_halton_jitter` (sigma=1.0, k=5) | Bilinear | 33.61 | 0.9733 | 1.113 |
| `gaussian_halton_jitter` (sigma=1.0, k=5) | Bicubic | 34.16 | 0.9768 | 0.377 |

### Phase 2 Single-Image Neural Baseline (`box_no_jitter`)

| Method | PSNR (dB) | SSIM | Recon ms/frame |
| :--- | :---: | :---: | :---: |
| Nearest | 34.79 | 0.9555 | 0.132 |
| Bilinear | 36.45 | 0.9874 | 1.187 |
| Bicubic | 37.34 | 0.9900 | 0.359 |
| **SISRNet (Pure NumPy)** | **37.96** | **0.9890** | **3.037** |

### Phase 3 Temporal Accumulation (`box_halton_jitter`, 30 Frames)

Judged against jitter-corrected Bicubic, the strongest single-frame analytical baseline on jittered input. Flicker is x1000, lower is better.

| Method | Textured PSNR (dB) | Textured flicker | Checkerboard PSNR (dB) | Checkerboard flicker |
| :--- | :---: | :---: | :---: | :---: |
| Bicubic (raw) | 34.45 | 14.19 | 18.50 | 89.07 |
| Bicubic (unjittered) | 37.19 | 3.69 | 19.21 | 42.27 |
| Naive EMA | 32.92 | 4.35 | 19.25 | 16.01 |
| TAAU (3x3 clamp) | 34.15 | 4.27 | 19.30 | 16.88 |
| Mask-guided EMA | 37.59 | 2.93 | 19.49 | 14.62 |
| **Confidence TAAU** | **37.94** | **2.42** | **20.55** | **6.42** |

## Visualizations

### Phase 1: Synthetic Pipeline & Motion Vectors
![Phase 1 Reconstruction Comparison](benchmarks/phase1/phase1_comparison.png)
![Phase 1 Motion Field and Validity Mask](benchmarks/phase1/phase1_motion_and_mask.png)
![Phase 1 Halton Jitter](benchmarks/phase1/phase1_halton_jitter.png)

### Phase 2: Neural Engine & SISR Baseline
Full training curves, learned residuals, error heatmaps, and internal layer activations are documented in **[docs/phase2.md](docs/phase2.md)**.

### Phase 3: Temporal Accumulation
![Phase 3 PSNR over Time](benchmarks/phase3/phase3_psnr_over_time.png)

Reconstructions, error maps, and findings are in **[docs/phase3.md](docs/phase3.md)**.

## Running Tests & Experiments

```powershell
uv sync
uv run pytest -s tests/python/
uv run python python/temporal_sr/experiments/train_sisr.py
uv run python python/temporal_sr/experiments/benchmark_temporal.py
```