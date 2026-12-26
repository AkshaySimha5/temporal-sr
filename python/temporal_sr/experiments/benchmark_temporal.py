import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd

from temporal_sr.baseline.bicubic import upscale_bicubic
from temporal_sr.data.config import DatasetConfig, DegradationConfig, SceneConfig
from temporal_sr.data.dataset import generate_dataset
from temporal_sr.metrics.image_quality import compute_psnr, compute_ssim
from temporal_sr.metrics.temporal_quality import (
    compute_disocclusion_mae,
    compute_flicker_error,
    compute_warping_error,
)
from temporal_sr.temporal.accumulation import accumulate_sequence
from temporal_sr.temporal.presets import CONFIDENCE_TAAU, PRESETS
from temporal_sr.temporal.unjitter import upscale_bicubic_unjittered

BACKGROUNDS = ("textured_gradient", "checkerboard")


def make_dataset(background: str, num_frames: int):
    """box_halton_jitter benchmark scene (the Phase 1 trajectories)."""
    return generate_dataset(
        DatasetConfig(
            scene=SceneConfig(num_frames=num_frames, background=background),
            degradation=DegradationConfig(method="box", scale=2, use_jitter=True),
        )
    )


def reconstruction_methods(ds) -> dict[str, Callable[[], np.ndarray]]:
    methods: dict[str, Callable[[], np.ndarray]] = {
        "bicubic_raw": lambda: np.stack([upscale_bicubic(f, 2) for f in ds.lr_frames]),
        "bicubic_unjittered": lambda: np.stack(
            [
                upscale_bicubic_unjittered(f, j, 2)
                for f, j in zip(ds.lr_frames, ds.jitter_offsets)
            ]
        ),
    }
    for name, cfg in PRESETS.items():
        methods[name] = lambda cfg=cfg: accumulate_sequence(
            ds.lr_frames, ds.jitter_offsets, ds.motion_vectors, cfg, ds.valid_mask
        )
    return methods


def accumulation_ceiling_psnr(hr_frames: np.ndarray) -> float:
    """
    PSNR of HR blurred by the [1/4, 1/2, 1/4] footprint each LR sample has when it
    lands exactly on an HR pixel (2x box average after a half-pixel bilinear shift).

    Approximates the best that averaging can reach without deconvolution.
    """
    p = np.pad(hr_frames, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    p = 0.25 * p[:, :, :-2] + 0.5 * p[:, :, 1:-1] + 0.25 * p[:, :, 2:]
    p = 0.25 * p[..., :-2] + 0.5 * p[..., 1:-1] + 0.25 * p[..., 2:]
    blurred = p.astype(np.float32)
    return float(np.mean([compute_psnr(b, h) for b, h in zip(blurred, hr_frames)]))


def benchmark(background: str, num_frames: int, repeats: int = 3) -> pd.DataFrame:
    ds = make_dataset(background, num_frames)
    hr = ds.hr_frames
    rows = []
    for name, run in reconstruction_methods(ds).items():
        # Latency covers reconstruction only; best of `repeats` runs.
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            pred = run()
            times.append(time.perf_counter() - t0)

        rows.append(
            {
                "method": name,
                "psnr_db": np.mean([compute_psnr(p, h) for p, h in zip(pred, hr)]),
                "ssim": np.mean([compute_ssim(p, h) for p, h in zip(pred, hr)]),
                "flicker_x1e3": 1e3 * compute_flicker_error(pred, hr),
                "warp_err_x1e3": 1e3 * compute_warping_error(pred, ds.motion_vectors, ds.valid_mask),
                "disocc_mae_x1e3": 1e3 * compute_disocclusion_mae(pred, hr, ds.valid_mask),
                "recon_ms_per_frame": min(times) * 1000.0 / num_frames,
            }
        )
    df = pd.DataFrame(rows)
    base = df.loc[df["method"] == "bicubic_unjittered", "psnr_db"].item()
    df.insert(2, "vs_unjittered_db", df["psnr_db"] - base)
    gt = 1e3 * compute_warping_error(hr, ds.motion_vectors, ds.valid_mask)
    print(
        f"\n{background}, {num_frames} frames (ground-truth warp_err_x1e3 = {gt:.2f}, "
        f"accumulation ceiling = {accumulation_ceiling_psnr(hr):.2f} dB)"
    )
    print(
        df.round(
            {
                "psnr_db": 2,
                "vs_unjittered_db": 2,
                "ssim": 4,
                "flicker_x1e3": 2,
                "warp_err_x1e3": 2,
                "disocc_mae_x1e3": 1,
                "recon_ms_per_frame": 2,
            }
        ).to_string(index=False)
    )
    return df


def ablate(num_frames: int = 30) -> pd.DataFrame:
    """PSNR of confidence_taau with one component removed at a time."""
    variants = {
        "full": CONFIDENCE_TAAU,
        "no confidence": replace(CONFIDENCE_TAAU, confidence_sigma=None),
        "no clamp": replace(CONFIDENCE_TAAU, clamp_history=False),
        "bilinear history": replace(CONFIDENCE_TAAU, history_filter="bilinear"),
        "fixed history weight": replace(CONFIDENCE_TAAU, progressive=False),
    }
    table: dict[str, dict[str, float]] = {}
    for background in BACKGROUNDS:
        ds = make_dataset(background, num_frames)
        table[background] = {}
        for name, cfg in variants.items():
            pred = accumulate_sequence(
                ds.lr_frames, ds.jitter_offsets, ds.motion_vectors, cfg, ds.valid_mask
            )
            psnrs = [compute_psnr(p, h) for p, h in zip(pred, ds.hr_frames)]
            table[background][name] = float(np.mean(psnrs))
    df = pd.DataFrame(table)
    print(f"\nconfidence_taau ablation, PSNR (dB), {num_frames} frames")
    print(df.round(2).to_string())
    return df


def main() -> None:
    for num_frames in (5, 30):
        for background in BACKGROUNDS:
            benchmark(background, num_frames)
    ablate()


if __name__ == "__main__":
    main()
