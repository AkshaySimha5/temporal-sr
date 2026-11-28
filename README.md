# temporal-sr

A from-scratch temporal super-resolution pipeline inspired by modern real-time reconstruction techniques (e.g., NVIDIA DLSS), built progressively in Python/NumPy before porting inference to C++20, SIMD, and CUDA.

## Current Status: Phase 1 Complete

Phase 1 provides a deterministic synthetic video-generation and degradation pipeline, exact backward motion vectors with disocclusion validity masks, spatial upscaling baselines, quality metrics, visualization utilities, and reproducible benchmarks—implemented strictly in pure NumPy.

## Project Structure

```text
temporal-sr/
├── pyproject.toml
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
│   ├── metrics/
│   │   └── image_quality.py           # Pure NumPy PSNR & SSIM ([0, 1] range)
│   └── visualizations/
│       ├── frames.py                  # Side-by-side reconstructions & motion quiver plots
│       └── sequences.py               # Subpixel Halton jitter scatter plots
└── tests/python/                      # 19 deterministic pytest unit & benchmark tests
```

## Core Conventions

* **Tensor Layout:** `CHW` (`[C, H, W]` per frame, `[T, C, H, W]` per sequence) in `float32`, values in `[0.0, 1.0]`.
* **Backward Motion Vectors (`[T, 2, H, W]`):** `previous(x + dx, y + dy) = current(x, y)`. An object translating by `(vx, vy)` has backward flow `(-vx, -vy)`. Frame `0`, out-of-bounds origins, and disoccluded pixels are marked `False` in `valid_mask`.
* **Subpixel Sampling Jitter (`[T, 2]`):** Deterministic Halton `(2, 3)` offsets in **LR pixel units** `[-0.5, 0.5)`, applied to the HR sampling grid as `(jx * scale, jy * scale)` during LR image formation.
* **Pixel-Center Alignment:** `x_src = (x_dst + 0.5) / scale - 0.5` (`align_corners=False`).

## Phase 1 Benchmarks (128x128 HR -> 64x64 LR, 5 Frames, 2x Scale)

### Historical Baseline (Initial Box Downsampling, Metric Time Included)

| Method | PSNR (dB) | SSIM | ms/frame (incl. metrics) |
| :--- | :---: | :---: | :---: |
| Nearest | 34.79 | 0.9555 | 10.23 |
| Bilinear | 36.45 | 0.9874 | 11.25 |
| Bicubic | 37.34 | 0.9900 | 10.98 |

### Refined Pipeline (Reconstruction Latency Decoupled from Metrics)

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

## Running Tests

```powershell
uv sync
uv run pytest -s tests/python/
```