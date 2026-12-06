import time
import numpy as np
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
from temporal_sr.nn.sisr import SISRNet
from temporal_sr.training.trainer import evaluate_sisr, train_sisr


def main() -> None:
    deg = DegradationConfig(method="box", scale=2, use_jitter=False)

    # Training data: two distinct synthetic scenes (gradient + checkerboard)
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

    # Held-out evaluation data: exact Phase 1 benchmark sequence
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

    # Train SISRNet from scratch in pure NumPy
    model = SISRNet(scale=2, hidden_channels=16, residual=True, seed=42)
    print("Training SISRNet (pure NumPy)...")
    train_sisr(
        model=model,
        lr_frames=train_lr,
        hr_frames=train_hr,
        steps=600,
        batch_size=8,
        patch_size_lr=32,
        lr=3e-3,
        seed=0,
        log_every=100,
    )

    # Compare against Phase 1 spatial baselines on identical eval frames
    rows = []
    for name, fn in [
        ("nearest", upscale_nearest),
        ("bilinear", upscale_bilinear),
        ("bicubic", upscale_bicubic),
    ]:
        t0 = time.perf_counter()
        preds = [fn(eval_ds.lr_frames[t], scale=2) for t in range(len(eval_ds.lr_frames))]
        recon_ms = (time.perf_counter() - t0) * 1000.0 / len(preds)
        psnrs = [compute_psnr(preds[t], eval_ds.hr_frames[t]) for t in range(len(preds))]
        ssims = [compute_ssim(preds[t], eval_ds.hr_frames[t]) for t in range(len(preds))]
        rows.append(
            {
                "method": name,
                "psnr_db": round(sum(psnrs) / len(psnrs), 2),
                "ssim": round(sum(ssims) / len(ssims), 4),
                "recon_ms_per_frame": round(recon_ms, 3),
            }
        )

    sisr_metrics = evaluate_sisr(model, eval_ds.lr_frames, eval_ds.hr_frames)
    rows.append({"method": "sisr_numpy", **sisr_metrics})

    df = pd.DataFrame(rows)
    print("\nPhase 2 Benchmark (Held-Out 128x128 Sequence, box_no_jitter):")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()