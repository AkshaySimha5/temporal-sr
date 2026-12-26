from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from temporal_sr.metrics.image_quality import compute_psnr

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")


def _chw_to_hwc(img: np.ndarray) -> np.ndarray:
    return np.clip(np.transpose(img, (1, 2, 0)), 0.0, 1.0)


def _save(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")


def plot_psnr_over_time(
    panels: dict[str, dict[str, np.ndarray]],
    baseline: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Per-frame PSNR, one panel per scene. `panels` maps scene -> method -> [T] PSNR.
    The `baseline` method is drawn as a dashed gray reference; up to three others.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 3.8), squeeze=False)
    for ax, (scene, curves) in zip(axes[0], panels.items()):
        others = [m for m in curves if m != baseline]
        if len(others) > len(SERIES_COLORS):
            raise ValueError(f"At most {len(SERIES_COLORS)} non-baseline methods, got {len(others)}")
        ax.plot(curves[baseline], color=MUTED, linewidth=1.8, linestyle="--", label=baseline)
        for name, color in zip(others, SERIES_COLORS):
            ax.plot(curves[name], color=color, linewidth=2.0, label=name)
        ax.set_title(scene, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("Frame", color=MUTED)
        ax.set_ylabel("PSNR (dB)", color=MUTED)
        ax.tick_params(colors=MUTED)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, save_path)
    return fig


def plot_temporal_comparison(
    hr: np.ndarray,
    recons: dict[str, np.ndarray],
    crop: tuple[int, int, int],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Row 1: zoomed crop (y, x, size) of ground truth and each reconstruction.
    Row 2: mean absolute error over RGB in the same crop, on one shared scale.
    PSNR titles refer to the full frame.
    """
    y, x, s = crop
    window = (slice(None), slice(y, y + s), slice(x, x + s))
    errors = {n: np.abs(p - hr)[window].mean(axis=0) for n, p in recons.items()}
    vmax = max(max(float(e.max()) for e in errors.values()), 1e-4)

    cols = len(recons) + 1
    fig, axes = plt.subplots(
        2, cols, figsize=(2.7 * cols, 5.8), layout="constrained", squeeze=False
    )
    axes[0, 0].imshow(_chw_to_hwc(hr[window]), interpolation="nearest")
    axes[0, 0].set_title("ground truth", fontsize=9.5, color=INK)
    im = None
    for i, (name, pred) in enumerate(recons.items(), start=1):
        axes[0, i].imshow(_chw_to_hwc(pred[window]), interpolation="nearest")
        axes[0, i].set_title(f"{name}\n{compute_psnr(pred, hr):.2f} dB", fontsize=9.5, color=INK)
        im = axes[1, i].imshow(errors[name], cmap="Blues", vmin=0.0, vmax=vmax)
    for ax in axes.flat:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes[1, 1:].tolist(), shrink=0.85, label="|pred - HR|")
    _save(fig, save_path)
    return fig
