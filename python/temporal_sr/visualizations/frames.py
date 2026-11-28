from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def _chw_to_hwc(img: np.ndarray) -> np.ndarray:
    return np.clip(np.transpose(img, (1, 2, 0)), 0.0, 1.0)


def plot_reconstruction_comparison(
    hr: np.ndarray,
    lr: np.ndarray,
    nearest: np.ndarray,
    bilinear: np.ndarray,
    bicubic: np.ndarray,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plots HR, LR, Nearest, Bilinear, and Bicubic frames side by side."""
    panels = [
        ("Ground Truth (HR)", hr),
        ("Degraded (LR)", lr),
        ("Nearest", nearest),
        ("Bilinear", bilinear),
        ("Bicubic", bicubic),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 3.2))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(_chw_to_hwc(img), interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig


def plot_motion_field(
    hr_frame: np.ndarray,
    motion_vector: np.ndarray,
    valid_mask: np.ndarray | None = None,
    stride: int = 8,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plots backward motion vectors as a quiver overlay on the HR frame."""
    _, H, W = hr_frame.shape
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    dx = motion_vector[0, ::stride, ::stride]
    dy = motion_vector[1, ::stride, ::stride]

    cols = 2 if valid_mask is not None else 1
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 4.5))
    ax0 = axes[0] if cols == 2 else axes

    ax0.imshow(_chw_to_hwc(hr_frame))
    ax0.quiver(xx, yy, dx, dy, color="yellow", angles="xy", scale_units="xy", scale=1.0)
    ax0.set_title("Backward Motion Field (dx, dy)")
    ax0.axis("off")

    if valid_mask is not None:
        axes[1].imshow(valid_mask, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Motion Validity Mask")
        axes[1].axis("off")

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig