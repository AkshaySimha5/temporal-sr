# Phase 3: Analytical Temporal Super-Resolution

Phase 3 reconstructs each HR frame from the current jittered LR frame plus motion-reprojected history, in pure NumPy and with no learned parameters.

## Acceptance Criterion

The original goal was to beat raw Bicubic on `box_halton_jitter` (34.73 dB). That number is low mainly because raw Bicubic never undoes the jitter shift: correcting it on a **single frame** already gives 37.08 dB. Phase 3 is therefore judged against **jitter-corrected Bicubic**, on both backgrounds.

## Implemented Components

* **`temporal/unjitter.py`:** Bicubic upscaling at `x_src = (x_dst + 0.5) / scale - 0.5 - jx`, and a per-pixel confidence based on the distance to the nearest LR sample taken this frame.
* **`temporal/warp.py`:** Backward warp `out(x, y) = prev(x + dx, y + dy)`, bilinear or Catmull-Rom.
* **`temporal/accumulation.py`:** Streaming `TemporalAccumulator`. Each pixel blends `out = a * current + (1 - a) * history` with `a = w / (W + w)`, where `W` is the accumulated history weight, capped at `(1 - alpha) / alpha`.
* **`temporal/presets.py`:** The four benchmarked settings:

| Preset | `alpha` | History rejection | Other |
| :--- | :---: | :--- | :--- |
| `naive_ema` | 0.4 | none | |
| `taau_clamp` | 0.4 | 3x3 LR neighbourhood clamp | |
| `mask_ema` | 0.4 | `valid_mask` | |
| `confidence_taau` | 0.1 | `valid_mask` + clamp | running average, sample confidence (`sigma=0.15`), bicubic history |

* **`metrics/temporal_quality.py`:**
  * *Flicker error* (needs ground truth): `mean |(pred_t - pred_{t-1}) - (hr_t - hr_{t-1})|`.
  * *Warping error* (no reference): `mean |pred_t - warp(pred_{t-1})|` over valid pixels.
  * *Disocclusion MAE*: error where no valid history exists, which exposes ghosting.

Settings were chosen on the Phase 2 training trajectories; the benchmark scenes below use different trajectories. The three textbook presets share one `alpha` so they differ only in history rejection.

## Results (`box_halton_jitter`, 128x128 HR, 2x, 30 Frames)

Lower is better for flicker, warping error and disocclusion MAE (all x1000). Latency covers reconstruction only.

### `textured_gradient` (ground-truth warping error 0.27)

| Method | PSNR (dB) | vs. baseline | SSIM | Flicker | Warp err | Disocc. MAE | ms/frame |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic (raw) | 34.45 | -2.74 | 0.9793 | 14.19 | 12.81 | 50.1 | 0.47 |
| **Bicubic (unjittered), baseline** | 37.19 | 0.00 | 0.9902 | 3.69 | 1.95 | 42.1 | 0.47 |
| `naive_ema` | 32.92 | -4.27 | 0.9792 | 4.35 | 1.70 | 125.4 | 1.53 |
| `taau_clamp` | 34.15 | -3.04 | 0.9819 | 4.27 | 1.61 | 111.5 | 2.72 |
| `mask_ema` | 37.59 | +0.40 | 0.9899 | 2.93 | 0.90 | 42.1 | 1.35 |
| **`confidence_taau`** | **37.94** | **+0.75** | **0.9903** | **2.42** | **0.56** | 42.1 | 6.75 |

### `checkerboard` (ground-truth warping error 0.34)

| Method | PSNR (dB) | vs. baseline | SSIM | Flicker | Warp err | Disocc. MAE | ms/frame |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic (raw) | 18.50 | -0.71 | 0.8010 | 89.07 | 87.35 | 112.2 | 0.47 |
| **Bicubic (unjittered), baseline** | 19.21 | 0.00 | 0.8217 | 42.27 | 40.00 | 101.1 | 0.48 |
| `naive_ema` | 19.25 | +0.04 | 0.8272 | 16.01 | 12.50 | 192.7 | 1.42 |
| `taau_clamp` | 19.30 | +0.09 | 0.8285 | 16.88 | 13.32 | 180.9 | 2.89 |
| `mask_ema` | 19.49 | +0.28 | 0.8367 | 14.62 | 11.75 | 101.1 | 1.41 |
| **`confidence_taau`** | **20.55** | **+1.34** | **0.8752** | **6.42** | **3.63** | 101.1 | 6.58 |

### Original 5-frame sequence (PSNR, dB)

| Method | `textured_gradient` | `checkerboard` |
| :--- | :---: | :---: |
| Bicubic (raw) | 34.73 | 18.86 |
| Bicubic (unjittered) | 37.08 | 19.43 |
| `naive_ema` | 34.09 | 19.88 |
| `taau_clamp` | 34.78 | 19.90 |
| `mask_ema` | 37.54 | 20.04 |
| **`confidence_taau`** | **37.86** | **20.66** |

### Ablation: `confidence_taau` with One Component Removed (30 Frames, PSNR dB)

| Variant | `textured_gradient` | `checkerboard` |
| :--- | :---: | :---: |
| Full | 37.94 | 20.55 |
| No sample confidence | 37.98 | 19.56 |
| No clamp | 37.21 | 20.53 |
| Bilinear history | 37.20 | 20.54 |
| Fixed history weight | 36.11 | 20.56 |

## Findings

1. **The criterion is met on both backgrounds** by `mask_ema` and `confidence_taau` in PSNR and both stability metrics. On SSIM for the textured scene, `confidence_taau` is effectively tied with the baseline and `mask_ema` is slightly below it.
2. **Rejecting disoccluded history matters most.** Without the mask, trails behind moving objects cost more than accumulation gains on the textured scene. On the tuning scenes, `naive_ema` and `taau_clamp` kept improving as `alpha` rose to 0.8, that is, as history was used less.
3. **Clamping alone is not enough here.** Near an object's trailing edge the 3x3 LR window (6x6 HR pixels) still contains the object's colour, so stale history passes the clamp.
4. **Different scenes need different components.** Sample confidence provides about 1 dB of the checkerboard's 1.34 dB gain, because pixels favour frames in which jitter placed a real sample on them, but it does not help the smooth textured scene. There the gain depends on the running average, the clamp and bicubic history, which barely affect the checkerboard.
5. **Accumulation is close to its limit.** Every LR sample is already an area average, so averaging more of them converges to a blurred HR image: about 38.82 dB (textured) and 20.67 dB (checkerboard). Going further needs learned or explicit sharpening, which is the case for Phase 4.

## Known Limitations

* `valid_mask` comes from the renderer's exact object IDs. A real engine would have to estimate it from depth and motion.
* On the textured scene `confidence_taau` does not win every frame; the baseline is ahead on several (6 of 30: frames 5, 17, 18, 21, 26, 29).
* Faint colour fringes remain in the trail of moving objects. Newly revealed pixels start from the current bicubic frame, which already bleeds colour across the edge.
* The background is static, so camera motion is not exercised.
* `SISRNet`'s 37.96 dB was measured on `box_no_jitter` and is not directly comparable with these numbers.

## Visualizations

### PSNR per Frame
![PSNR over time](../benchmarks/phase3/phase3_psnr_over_time.png)

### Reconstructions and Error Maps (Frame 12, Cropped)
![Textured comparison](../benchmarks/phase3/phase3_comparison_textured_gradient.png)
![Checkerboard comparison](../benchmarks/phase3/phase3_comparison_checkerboard.png)

## Reproducing

```powershell
uv run pytest tests/python/test_phase3_temporal.py
uv run python python/temporal_sr/experiments/benchmark_temporal.py
uv run python python/temporal_sr/experiments/inspect_phase3.py
```
