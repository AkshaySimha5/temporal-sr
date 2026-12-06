from pathlib import Path
import matplotlib.pyplot as plt

from temporal_sr.baseline.bicubic import upscale_bicubic
from temporal_sr.baseline.bilinear import upscale_bilinear
from temporal_sr.baseline.nearest import upscale_nearest
from temporal_sr.data.config import DatasetConfig, DegradationConfig, SceneConfig
from temporal_sr.data.dataset import generate_dataset
from temporal_sr.visualizations.frames import (
    plot_motion_field,
    plot_reconstruction_comparison,
)
from temporal_sr.visualizations.sequences import plot_jitter_positions


def main() -> None:
    out_dir = Path("benchmarks/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = DatasetConfig(
        scene=SceneConfig(num_frames=16, height=128, width=128, background="textured_gradient"),
        degradation=DegradationConfig(method="box", scale=2, use_jitter=True),
    )
    ds = generate_dataset(cfg)

    # Pick a mid-sequence frame where both shapes are moving and overlapping/separating
    t = 10
    lr = ds.lr_frames[t]

    fig1 = plot_reconstruction_comparison(
        hr=ds.hr_frames[t],
        lr=lr,
        nearest=upscale_nearest(lr, scale=2),
        bilinear=upscale_bilinear(lr, scale=2),
        bicubic=upscale_bicubic(lr, scale=2),
        save_path=out_dir / "phase1_comparison.png",
    )
    fig2 = plot_motion_field(
        hr_frame=ds.hr_frames[t],
        motion_vector=ds.motion_vectors[t],
        valid_mask=ds.valid_mask[t],
        stride=8,
        save_path=out_dir / "phase1_motion_and_mask.png",
    )
    fig3 = plot_jitter_positions(
        jitter_offsets=ds.jitter_offsets[:8],
        save_path=out_dir / "phase1_halton_jitter.png",
    )

    plt.show()
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)


if __name__ == "__main__":
    main()