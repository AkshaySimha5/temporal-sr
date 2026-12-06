from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from temporal_sr.metrics.image_quality import compute_psnr
from temporal_sr.nn.sisr import SISRNet


def _chw_to_hwc(img: np.ndarray) -> np.ndarray:
    return np.clip(np.transpose(img, (1, 2, 0)), 0.0, 1.0)


def plot_training_loss(
    history: list[float],
    window: int = 20,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plots per-step training loss with a moving-average trendline."""
    steps = np.arange(1, len(history) + 1)
    vals = np.asarray(history, dtype=np.float32)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(steps, vals, alpha=0.35, color="#1f77b4", label="Step MSE")

    if len(vals) >= window:
        kernel = np.ones(window, dtype=np.float32) / window
        smooth = np.convolve(vals, kernel, mode="valid")
        ax.plot(
            steps[window - 1 :],
            smooth,
            color="#d62728",
            linewidth=2.0,
            label=f"{window}-step Moving Avg",
        )

    ax.set_yscale("log")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("MSE Loss (log scale)")
    ax.set_title("SISRNet Training Convergence (Pure NumPy)")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_sisr_vs_baselines(
    hr: np.ndarray,
    lr: np.ndarray,
    nearest: np.ndarray,
    bilinear: np.ndarray,
    bicubic: np.ndarray,
    sisr: np.ndarray,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    2-row comparison:
      Row 1: HR, LR, Nearest, Bilinear, Bicubic, SISRNet (with PSNR titles)
      Row 2: Learned Residual (SISR - Bicubic) + amplified |pred - HR| error maps
    """
    top_panels = [
        ("Ground Truth (HR)", hr),
        ("Input (LR)", lr),
        (f"Nearest ({compute_psnr(nearest, hr):.2f} dB)", nearest),
        (f"Bilinear ({compute_psnr(bilinear, hr):.2f} dB)", bilinear),
        (f"Bicubic ({compute_psnr(bicubic, hr):.2f} dB)", bicubic),
        (f"SISRNet ({compute_psnr(sisr, hr):.2f} dB)", sisr),
    ]

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.2))

    # Row 1: Reconstructions
    for ax, (title, img) in zip(axes[0], top_panels):
        ax.imshow(_chw_to_hwc(img), interpolation="nearest")
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    # Row 2, Col 0: Blank / legend note
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.5,
        0.5,
        "Row 2:\nLearned Residual\n& Error Heatmaps\n(|pred - HR|)\nBrighter = Higher Error",
        ha="center",
        va="center",
        fontsize=9,
    )

    # Row 2, Col 1: Learned Residual (SISR - Bicubic), centered at 0.5 gray
    residual = sisr - bicubic
    res_vis = np.clip(0.5 + 4.0 * np.mean(residual, axis=0), 0.0, 1.0)
    axes[1, 1].imshow(res_vis, cmap="coolwarm", vmin=0.0, vmax=1.0)
    axes[1, 1].set_title("Learned Residual\n(SISR - Bicubic) x4", fontsize=9)
    axes[1, 1].axis("off")

    # Row 2, Cols 2-5: Mean absolute error heatmaps across RGB
    err_items = [
        ("Nearest Error", nearest),
        ("Bilinear Error", bilinear),
        ("Bicubic Error", bicubic),
        ("SISRNet Error", sisr),
    ]
    vmax = max(float(np.mean(np.abs(nearest - hr), axis=0).max()), 1e-4)
    for ax, (title, pred) in zip(axes[1, 2:], err_items):
        err_map = np.mean(np.abs(pred - hr), axis=0)
        ax.imshow(err_map, cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_layer_activations(
    model: SISRNet,
    lr_frame: np.ndarray,
    num_channels: int = 8,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Visualizes intermediate feature maps from Conv1+LeakyReLU and Conv2+LeakyReLU
    for a single [3, H, W] LR frame.
    """
    x = lr_frame[None, ...]  # [1, 3, H, W]

    # Forward step-by-step to capture activations after each LeakyReLU
    h = x
    captured: list[tuple[str, np.ndarray]] = []
    conv_idx = 0
    for layer in model.layers:
        h = layer.forward(h)
        if layer.__class__.__name__ == "LeakyReLU":
            conv_idx += 1
            captured.append((f"Layer {conv_idx} (Conv+LeakyReLU)", h[0]))

    rows = len(captured)
    cols = min(num_channels, captured[0][1].shape[0])
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.3 * rows))
    if rows == 1:
        axes = axes[None, :]

    for r, (name, feat) in enumerate(captured):
        for c in range(cols):
            ax = axes[r, c]
            fmap = feat[c]
            ax.imshow(fmap, cmap="viridis")
            if c == 0:
                ax.set_ylabel(name, fontsize=9)
            ax.set_title(f"Ch {c}", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("SISRNet Internal Feature Maps (LR Input -> Hidden Representations)", fontsize=11)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig