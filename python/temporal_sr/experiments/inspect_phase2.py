from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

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
from temporal_sr.nn.sisr import SISRNet
from temporal_sr.training.trainer import train_sisr
from temporal_sr.visualizations.nn_viz import (
    plot_layer_activations,
    plot_sisr_vs_baselines,
    plot_training_loss,
)


def main() -> None:
    out_dir = Path("benchmarks/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)
    deg = DegradationConfig(method="box", scale=2, use_jitter=False)

    # Training sequences (gradient + checkerboard)
    train_ds_1 = generate_dataset(
        DatasetConfig(
            scene=SceneConfig(
                num_frames=15,
                height=128,
                width=128,
                background="textured_gradient",
                square=SquareSpec(size=28.0, x0=10.0, y0=15.0, vx=2.0, vy=1.8),
                circle=CircleSpec(radius=16.0, x0=105.0, y0=85.0, vx=-2.2, vy=-1.2),
            ),
            degradation=deg,
        )
    )
    train_ds_2 = generate_dataset(
        DatasetConfig(
            scene=SceneConfig(
                num_frames=15,
                height=128,
                width=128,
                background="checkerboard",
                square=SquareSpec(size=24.0, x0=70.0, y0=20.0, vx=-1.5, vy=2.0),
                circle=CircleSpec(radius=18.0, x0=30.0, y0=90.0, vx=2.4, vy=-1.5),
            ),
            degradation=deg,
        )
    )
    train_lr = np.concatenate([train_ds_1.lr_frames, train_ds_2.lr_frames], axis=0)
    train_hr = np.concatenate([train_ds_1.hr_frames, train_ds_2.hr_frames], axis=0)

    # Held-out evaluation sequence
    eval_ds = generate_dataset(
        DatasetConfig(
            scene=SceneConfig(
                num_frames=5,
                height=128,
                width=128,
                background="textured_gradient",
                square=SquareSpec(size=25.6, x0=19.2, y0=25.6, vx=2.5, vy=1.5),
                circle=CircleSpec(radius=15.36, x0=99.84, y0=44.8, vx=-2.0, vy=0.8),
            ),
            degradation=deg,
        )
    )

    model = SISRNet(scale=2, hidden_channels=16, residual=True, seed=42)
    history = train_sisr(
        model=model,
        lr_frames=train_lr,
        hr_frames=train_hr,
        steps=600,
        batch_size=8,
        patch_size_lr=32,
        lr=3e-3,
        seed=0,
        log_every=150,
    )

    t = 2
    lr = eval_ds.lr_frames[t]
    hr = eval_ds.hr_frames[t]
    sisr = np.clip(model.forward(lr[None, ...])[0], 0.0, 1.0)

    fig1 = plot_training_loss(history, save_path=out_dir / "phase2_training_loss.png")
    fig2 = plot_sisr_vs_baselines(
        hr=hr,
        lr=lr,
        nearest=upscale_nearest(lr, 2),
        bilinear=upscale_bilinear(lr, 2),
        bicubic=upscale_bicubic(lr, 2),
        sisr=sisr,
        save_path=out_dir / "phase2_sisr_vs_baselines.png",
    )
    fig3 = plot_layer_activations(
        model=model,
        lr_frame=lr,
        num_channels=8,
        save_path=out_dir / "phase2_layer_activations.png",
    )

    plt.show()
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)


if __name__ == "__main__":
    main()