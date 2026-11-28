import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless testing
import matplotlib.pyplot as plt
import numpy as np
import pytest

from temporal_sr.baseline.bicubic import upscale_bicubic
from temporal_sr.baseline.bilinear import upscale_bilinear
from temporal_sr.baseline.nearest import upscale_nearest
from temporal_sr.data.config import DatasetConfig, DegradationConfig, SceneConfig
from temporal_sr.data.dataset import generate_dataset
from temporal_sr.metrics.image_quality import compute_psnr, compute_ssim
from temporal_sr.visualizations.frames import plot_motion_field, plot_reconstruction_comparison
from temporal_sr.visualizations.sequences import plot_jitter_positions


def test_metrics_identical_and_analytical_psnr():
    img = np.full((3, 16, 16), 0.5, dtype=np.float32)
    assert compute_psnr(img, img) == float("inf")
    assert np.isclose(compute_ssim(img, img), 1.0, atol=1e-6)

    # Constant error of 0.1 -> MSE = 0.01 -> PSNR = 10 * log10(1 / 0.01) = 20.0 dB
    shifted = np.full((3, 16, 16), 0.6, dtype=np.float32)
    assert np.isclose(compute_psnr(shifted, img), 20.0, atol=1e-5)


def test_metrics_invalid_inputs_raise():
    a = np.zeros((3, 16, 16), dtype=np.float32)
    b = np.zeros((3, 16, 15), dtype=np.float32)
    with pytest.raises(ValueError):
        compute_psnr(a, b)
    with pytest.raises(ValueError):
        compute_ssim(a, b)
    with pytest.raises(ValueError):
        compute_psnr(a, a, max_val=0.0)


def test_baselines_constant_image_and_validation():
    const_img = np.full((3, 8, 8), 0.35, dtype=np.float32)
    for fn in (upscale_nearest, upscale_bilinear, upscale_bicubic):
        out = fn(const_img, scale=2)
        assert out.shape == (3, 16, 16)
        assert out.dtype == np.float32
        assert np.allclose(out, 0.35, atol=1e-5)

        with pytest.raises(ValueError):
            fn(const_img, scale=0)
        with pytest.raises(ValueError):
            fn(np.zeros((8, 8), dtype=np.float32), scale=2)


def test_visualization_smoke(tmp_path):
    ds = generate_dataset(
        DatasetConfig(
            scene=SceneConfig(num_frames=3, height=32, width=32),
            degradation=DegradationConfig(method="box", scale=2, use_jitter=True),
        )
    )
    t = 1
    lr = ds.lr_frames[t]
    fig1 = plot_reconstruction_comparison(
        ds.hr_frames[t],
        lr,
        upscale_nearest(lr, 2),
        upscale_bilinear(lr, 2),
        upscale_bicubic(lr, 2),
        save_path=tmp_path / "comparison.png",
    )
    fig2 = plot_motion_field(
        ds.hr_frames[t],
        ds.motion_vectors[t],
        ds.valid_mask[t],
        save_path=tmp_path / "motion.png",
    )
    fig3 = plot_jitter_positions(ds.jitter_offsets, save_path=tmp_path / "jitter.png")

    assert (tmp_path / "comparison.png").exists()
    assert (tmp_path / "motion.png").exists()
    assert (tmp_path / "jitter.png").exists()
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)