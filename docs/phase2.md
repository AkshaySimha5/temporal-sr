# Phase 2: From-Scratch NumPy Neural Network & SISR Baseline

Phase 2 implements a complete convolutional neural network engine in pure NumPy—without PyTorch, TensorFlow, JAX, or any external autograd library—and trains a Single-Image Super-Resolution (`SISRNet`) baseline to beat the Phase 1 Bicubic benchmark.

## Implemented Components

### Core Primitives (`python/temporal_sr/nn/`)
* **`Conv2D` (`layers/conv2d.py`):** Forward pass unfolds `[N, C, H, W]` patches via `numpy.lib.stride_tricks.sliding_window_view` (`im2col`) and executes convolution as a single BLAS-backed matrix multiplication (`@`). Backward pass computes analytical `grad_weight`, `grad_bias`, and `grad_input` (`col2im`). Weights use He (Kaiming) initialization.
* **`PixelShuffle` (`layers/pixel_shuffle.py`):** Sub-pixel rearrangement from `[N, C * r^2, H, W]` to `[N, C, H * r, W * r]` with exact inverse reshape/transpose in `backward()`.
* **`LeakyReLU` (`activations.py`):** Elementwise activation with `alpha=0.1` and cached boolean mask for backprop.
* **Losses (`losses.py`):** `MSELoss` (directly optimizes PSNR) and `CharbonnierLoss` (smooth L1-like loss with `eps=1e-3`).
* **`Adam` (`optimizers.py`):** Bias-corrected first and second moment estimation (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`, optional `weight_decay`).

### `SISRNet` Architecture (`nn/sisr.py`)
A 3-layer residual ESPCN-style network (`4,508` trainable parameters at `hidden_channels=16`, `scale=2`):

```text
Input LR [N, 3, H, W]
  ├──► Conv2D(3 -> 16, k=3, p=1) -> LeakyReLU(0.1)
  │    -> Conv2D(16 -> 16, k=3, p=1) -> LeakyReLU(0.1)
  │    -> Conv2D(16 -> 12, k=3, p=1)  [weights scaled by 0.01 at init]
  │    -> PixelShuffle(r=2)           [learned high-frequency residual]
  │                                          │
  └──► upscale_bicubic(scale=2) ─────────────┴──► (+) ──► HR Output [N, 3, 2H, 2W]
```

## Verification & Training Setup

* **Numerical Gradient Checking:** Analytical `backward()` passes for `Conv2D` (input, weight, bias), `PixelShuffle`, `LeakyReLU`, and `CharbonnierLoss` are verified against central finite differences (`atol=1e-3`, `rtol=1e-2`) in `tests/python/test_phase2_layers.py` and `test_phase2_sisr.py`.
* **Training Data:** 30 synthetic frames (`128x128` HR -> `64x64` LR, `box_no_jitter`) combining 15 `textured_gradient` frames and 15 `checkerboard` frames with distinct object trajectories.
* **Optimization:** 600 steps, `batch_size=8`, random `32x32` LR (`64x64` HR) aligned patches, `MSELoss`, `Adam(lr=3e-3)` with cosine learning-rate decay.

## Benchmark Results (Held-Out 128x128 Sequence, 5 Frames, `box_no_jitter`, 2x)

*Reconstruction latency is measured independently of PSNR/SSIM computation:*

| Method | PSNR (dB) | SSIM | Recon ms/frame |
| :--- | :---: | :---: | :---: |
| Nearest | 34.79 | 0.9555 | 0.132 |
| Bilinear | 36.45 | 0.9874 | 1.187 |
| Bicubic | 37.34 | 0.9900 | 0.359 |
| **SISRNet (Pure NumPy)** | **37.96** | **0.9890** | **3.037** |

`SISRNet` improves over the Bicubic baseline by **+0.62 dB** on held-out frames.

## Visualizations

### 1. Training Convergence
![SISRNet Training Loss](../benchmarks/phase2/phase2_training_loss.png)

### 2. Input vs. Output, Baselines, Learned Residual & Error Heatmaps
Row 1 compares Ground Truth, LR input, all three spatial baselines, and `SISRNet`. Row 2 shows the amplified learned residual (`SISR - Bicubic`) and mean absolute error (`|pred - HR|`) heatmaps.

![SISRNet vs Baselines](../benchmarks/phase2/phase2_sisr_vs_baselines.png)

### 3. Internal Layer Activations
Intermediate feature maps from `Conv1 + LeakyReLU` and `Conv2 + LeakyReLU` on a held-out LR frame, showing learned edge and gradient responses.

![SISRNet Layer Activations](../benchmarks/phase2/phase2_layer_activations.png)