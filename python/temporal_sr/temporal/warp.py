from typing import Literal

import numpy as np

from temporal_sr.baseline.bicubic import _cubic_weights


def warp_backward(
    prev: np.ndarray,
    motion: np.ndarray,
    method: Literal["bilinear", "bicubic"] = "bilinear",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reprojects the previous frame onto the current pixel grid.

    Convention: output(x, y) = prev(x + dx, y + dy), with motion[0] = dx and
    motion[1] = dy in pixels of prev.

    Args:
        prev: [C, H, W] float32 previous frame or history buffer.
        motion: [2, H, W] backward motion vectors.
        method: Resampling filter. Bicubic (Catmull-Rom) blurs far less under
            repeated reprojection, but may overshoot; output is not clipped.

    Returns:
        warped: [C, H, W] float32, with out-of-bounds taps clamped to the edge.
        in_bounds: [H, W] bool, True where the source point lies inside prev.
    """
    if prev.ndim != 3:
        raise ValueError(f"prev must have shape [C, H, W], got {prev.shape}")
    _, H, W = prev.shape
    if motion.shape != (2, H, W):
        raise ValueError(f"motion must have shape (2, {H}, {W}), got {motion.shape}")

    if method not in ("bilinear", "bicubic"):
        raise ValueError(f"Unsupported warp method: {method}")

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    src_x = xx + motion[0]
    src_y = yy + motion[1]
    in_bounds = (src_x >= 0) & (src_x <= W - 1) & (src_y >= 0) & (src_y <= H - 1)

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    fx = (src_x - x0).astype(np.float32)
    fy = (src_y - y0).astype(np.float32)

    if method == "bilinear":
        offsets = (0, 1)
        weights_x = (1.0 - fx, fx)
        weights_y = (1.0 - fy, fy)
    else:
        offsets = (-1, 0, 1, 2)
        weights_x = tuple(_cubic_weights(fx - o) for o in offsets)
        weights_y = tuple(_cubic_weights(fy - o) for o in offsets)

    out = np.zeros_like(prev, dtype=np.float32)
    for oy, wy in zip(offsets, weights_y):
        iy = np.clip(y0 + oy, 0, H - 1)
        for ox, wx in zip(offsets, weights_x):
            ix = np.clip(x0 + ox, 0, W - 1)
            out += prev[:, iy, ix] * (wy * wx)
    return out, in_bounds
