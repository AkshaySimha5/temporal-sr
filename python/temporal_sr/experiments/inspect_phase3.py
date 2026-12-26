from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from temporal_sr.experiments.benchmark_temporal import (
    BACKGROUNDS,
    make_dataset,
    reconstruction_methods,
)
from temporal_sr.metrics.image_quality import compute_psnr
from temporal_sr.visualizations.temporal_viz import plot_psnr_over_time, plot_temporal_comparison

CURVES = ("bicubic_unjittered", "taau_clamp", "mask_ema", "confidence_taau")
PANELS = ("bicubic_unjittered", "naive_ema", "taau_clamp", "mask_ema", "confidence_taau")


def main() -> None:
    out_dir = Path("benchmarks/phase3")
    t = 12  # both shapes are moving and have left a trail behind them
    curves: dict[str, dict[str, np.ndarray]] = {}

    for background in BACKGROUNDS:
        ds = make_dataset(background, 30)
        preds = {name: run() for name, run in reconstruction_methods(ds).items()}
        curves[background] = {
            n: np.array([compute_psnr(p, h) for p, h in zip(preds[n], ds.hr_frames)])
            for n in CURVES
        }
        plot_temporal_comparison(
            hr=ds.hr_frames[t],
            recons={n: preds[n][t] for n in PANELS},
            crop=(32, 32, 56),
            save_path=out_dir / f"phase3_comparison_{background}.png",
        )
    plot_psnr_over_time(
        curves, baseline="bicubic_unjittered", save_path=out_dir / "phase3_psnr_over_time.png"
    )

    plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
