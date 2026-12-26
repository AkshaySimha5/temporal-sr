from dataclasses import dataclass
from typing import Literal

import numpy as np

from temporal_sr.temporal.unjitter import (
    sample_confidence,
    unjittered_source_coords,
    upscale_bicubic_unjittered,
)
from temporal_sr.temporal.warp import warp_backward


@dataclass(frozen=True)
class AccumulationConfig:
    """
    Per-pixel temporal blend:  out = a * current + (1 - a) * history.

    The history carries an accumulated weight W, and a = w / (W + w), where w is
    the current sample's weight. W is capped at (1 - alpha) / alpha, so alpha is
    the steady-state share of a full-weight (w = 1) current sample.
    """

    alpha: float = 0.1
    # True: W grows from 0, giving a running average until the cap is reached.
    # False: W sits at the cap wherever history is usable (textbook EMA).
    progressive: bool = False
    # Reject history at disoccluded pixels using the renderer's validity mask.
    use_valid_mask: bool = False
    # Clamp history to the colour range of the 3x3 LR neighbourhood.
    clamp_history: bool = False
    # Weight current samples by distance to the nearest LR sample (LR pixels).
    confidence_sigma: float | None = None
    history_filter: Literal["bilinear", "bicubic"] = "bilinear"

    def validate(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.confidence_sigma is not None and self.confidence_sigma <= 0.0:
            raise ValueError(f"confidence_sigma must be > 0, got {self.confidence_sigma}")


def neighborhood_bounds(
    lr: np.ndarray, jitter: np.ndarray, scale: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-channel min/max over the 3x3 LR neighbourhood centred on the LR sample
    nearest to each HR pixel. Returns two [C, H*scale, W*scale] arrays.
    """
    _, H, W = lr.shape
    padded = np.pad(lr, ((0, 0), (1, 1), (1, 1)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    lo, hi = windows.min(axis=(3, 4)), windows.max(axis=(3, 4))

    ix = np.rint(unjittered_source_coords(W * scale, scale, float(jitter[0]))).astype(np.int32)
    iy = np.rint(unjittered_source_coords(H * scale, scale, float(jitter[1]))).astype(np.int32)
    ix = np.clip(ix, 0, W - 1)[None, :]
    iy = np.clip(iy, 0, H - 1)[:, None]
    return lo[:, iy, ix], hi[:, iy, ix]


class TemporalAccumulator:
    """Streaming temporal upscaler: feed LR frames in order, get HR frames out."""

    def __init__(self, config: AccumulationConfig, scale: int = 2):
        config.validate()
        self.config = config
        self.scale = scale
        self.reset()

    def reset(self) -> None:
        self._color: np.ndarray | None = None
        self._weight: np.ndarray | None = None

    def step(
        self,
        lr: np.ndarray,
        jitter: np.ndarray,
        motion: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Args:
            lr: [C, H, W] jittered LR frame.
            jitter: (jx, jy) in LR pixel units.
            motion: [2, H*scale, W*scale] backward motion in HR pixels.
            valid_mask: [H*scale, W*scale] bool; required if use_valid_mask.
        """
        cfg = self.config
        if cfg.use_valid_mask and valid_mask is None:
            raise ValueError("valid_mask is required when use_valid_mask=True")

        current = upscale_bicubic_unjittered(lr, jitter, self.scale)
        if cfg.confidence_sigma is None:
            w = np.ones(current.shape[1:], dtype=np.float32)
        else:
            w = sample_confidence(lr.shape[1:], jitter, self.scale, cfg.confidence_sigma)

        cap = np.float32((1.0 - cfg.alpha) / cfg.alpha)
        if self._color is None:
            out, hist_w = current, np.zeros_like(w)
        else:
            history, usable = warp_backward(self._color, motion, cfg.history_filter)
            if cfg.use_valid_mask:
                usable = usable & valid_mask
            if cfg.clamp_history:
                lo, hi = neighborhood_bounds(lr, jitter, self.scale)
                history = np.clip(history, lo, hi)
            if cfg.progressive:
                hist_w = warp_backward(self._weight[None], motion)[0][0]
            else:
                hist_w = np.full_like(w, cap)
            hist_w = np.where(usable, hist_w, 0.0)

            total = hist_w + w
            # A vanishing total means neither source is trusted: use the current frame.
            a = np.where(total > 1e-8, w / np.maximum(total, 1e-8), 1.0)
            out = np.clip(a * current + (1.0 - a) * history, 0.0, 1.0).astype(np.float32)

        self._color = out
        self._weight = np.minimum(hist_w + w, cap).astype(np.float32)
        return out.copy()


def accumulate_sequence(
    lr_frames: np.ndarray,
    jitter_offsets: np.ndarray,
    motion_vectors: np.ndarray,
    config: AccumulationConfig,
    valid_mask: np.ndarray | None = None,
    scale: int = 2,
) -> np.ndarray:
    """Runs a fresh TemporalAccumulator over [T, C, H, W] LR frames."""
    acc = TemporalAccumulator(config, scale)
    return np.stack(
        [
            acc.step(
                lr_frames[t],
                jitter_offsets[t],
                motion_vectors[t],
                None if valid_mask is None else valid_mask[t],
            )
            for t in range(len(lr_frames))
        ]
    )
