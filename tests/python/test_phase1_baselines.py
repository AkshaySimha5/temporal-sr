import time
import pandas as pd

from temporal_sr.baseline.bicubic import upscale_bicubic
from temporal_sr.baseline.bilinear import upscale_bilinear
from temporal_sr.baseline.nearest import upscale_nearest
from temporal_sr.data.config import (
    CircleSpec,
    DatasetConfig,
    DegradationConfig,
    SceneConfig,
    SquareSpec,
)
from temporal_sr.data.dataset import generate_dataset
from temporal_sr.metrics.image_quality import compute_psnr, compute_ssim


def _benchmark_config(label: str, cfg: DatasetConfig) -> pd.DataFrame:
    ds = generate_dataset(cfg)
    scale = cfg.degradation.scale
    methods = {
        "nearest": upscale_nearest,
        "bilinear": upscale_bilinear,
        "bicubic": upscale_bicubic,
    }

    rows = []
    for name, fn in methods.items():
        # 1. Measure reconstruction latency ONLY
        t0 = time.perf_counter()
        preds = [fn(ds.lr_frames[t], scale=scale) for t in range(len(ds.lr_frames))]
        recon_ms = (time.perf_counter() - t0) * 1000.0 / len(preds)

        # 2. Compute quality metrics separately
        psnrs = [compute_psnr(preds[t], ds.hr_frames[t]) for t in range(len(preds))]
        ssims = [compute_ssim(preds[t], ds.hr_frames[t]) for t in range(len(preds))]

        rows.append(
            {
                "config": label,
                "method": name,
                "psnr_db": round(sum(psnrs) / len(psnrs), 2),
                "ssim": round(sum(ssims) / len(ssims), 4),
                "recon_ms_per_frame": round(recon_ms, 3),
            }
        )

    return pd.DataFrame(rows)


def test_spatial_baselines_benchmark():
    scene = SceneConfig(
        num_frames=5,
        height=128,
        width=128,
        background="textured_gradient",
        square=SquareSpec(size=25.6, x0=19.2, y0=25.6, vx=2.5, vy=1.5),
        circle=CircleSpec(radius=15.36, x0=99.84, y0=44.8, vx=-2.0, vy=0.8),
    )

    configs = [
        ("box_no_jitter", DatasetConfig(scene=scene, degradation=DegradationConfig(method="box", scale=2, use_jitter=False))),
        ("box_halton_jitter", DatasetConfig(scene=scene, degradation=DegradationConfig(method="box", scale=2, use_jitter=True))),
        ("gaussian_halton_jitter", DatasetConfig(scene=scene, degradation=DegradationConfig(method="gaussian", scale=2, use_jitter=True, gaussian_sigma=1.0, gaussian_kernel_size=5))),
    ]

    frames = [_benchmark_config(label, cfg) for label, cfg in configs]
    df = pd.concat(frames, ignore_index=True)
    print("\n" + df.to_string(index=False))

    # On unjittered box downsampling, Bicubic must strictly beat Bilinear and Nearest
    unjittered = df[df["config"] == "box_no_jitter"].set_index("method")["psnr_db"]
    assert unjittered["bicubic"] > unjittered["bilinear"] > unjittered["nearest"]