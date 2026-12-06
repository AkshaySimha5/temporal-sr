import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from temporal_sr.baseline.bicubic import upscale_bicubic
from temporal_sr.baseline.bilinear import upscale_bilinear
from temporal_sr.baseline.nearest import upscale_nearest
from temporal_sr.data.config import DatasetConfig, DegradationConfig, SceneConfig
from temporal_sr.data.dataset import generate_dataset
from temporal_sr.nn.sisr import SISRNet
from temporal_sr.visualizations.nn_viz import (
    plot_layer_activations,
    plot_sisr_vs_baselines,
    plot_training_loss,
)


def test_phase2_visualizations_smoke(tmp_path):
    ds = generate_dataset(
        DatasetConfig(
            scene=SceneConfig(num_frames=2, height=32, width=32),
            degradation=DegradationConfig(method="box", scale=2, use_jitter=False),
        )
    )
    model = SISRNet(scale=2, hidden_channels=8, residual=True, seed=0)
    lr = ds.lr_frames[0]
    hr = ds.hr_frames[0]
    sisr = np.clip(model.forward(lr[None, ...])[0], 0.0, 1.0)

    fig1 = plot_training_loss([0.05, 0.03, 0.02, 0.01], window=2, save_path=tmp_path / "loss.png")
    fig2 = plot_sisr_vs_baselines(
        hr, lr, upscale_nearest(lr, 2), upscale_bilinear(lr, 2), upscale_bicubic(lr, 2), sisr,
        save_path=tmp_path / "compare.png",
    )
    fig3 = plot_layer_activations(model, lr, num_channels=4, save_path=tmp_path / "acts.png")

    assert (tmp_path / "loss.png").exists()
    assert (tmp_path / "compare.png").exists()
    assert (tmp_path / "acts.png").exists()
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)