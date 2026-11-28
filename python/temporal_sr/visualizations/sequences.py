from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_jitter_positions(
    jitter_offsets: np.ndarray,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plots [T, 2] subpixel sampling jitter positions in LR pixel space [-0.5, 0.5)."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(jitter_offsets[:, 0], jitter_offsets[:, 1], c=np.arange(len(jitter_offsets)), cmap="viridis")
    for idx, (jx, jy) in enumerate(jitter_offsets):
        ax.annotate(str(idx), (jx, jy), textcoords="offset points", xytext=(4, 4), fontsize=8)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal")
    ax.set_xlabel("jx (LR pixels)")
    ax.set_ylabel("jy (LR pixels)")
    ax.set_title("Subpixel Sampling Jitter Positions")
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig