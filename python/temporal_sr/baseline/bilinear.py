import numpy as np
from temporal_sr.baseline.nearest import _validate_upscale_inputs


def upscale_bilinear(img: np.ndarray, scale: int = 2) -> np.ndarray:
    """
    Vectorized bilinear upscaling for [C, H, W] float32 arrays.

    Coordinate convention:
        Pixel-center mapping (align_corners=False):
            x_src = (x_dst + 0.5) / scale - 0.5
            y_src = (y_dst + 0.5) / scale - 0.5
        Out-of-bounds neighbor indices are clamped to [0, H-1] and [0, W-1].
    """
    _validate_upscale_inputs(img, scale)
    if scale == 1:
        return np.clip(img, 0.0, 1.0).astype(np.float32, copy=True)

    _, H, W = img.shape
    out_H, out_W = H * scale, W * scale

    y = (np.arange(out_H, dtype=np.float32) + 0.5) / scale - 0.5
    x = (np.arange(out_W, dtype=np.float32) + 0.5) / scale - 0.5

    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]

    y0 = np.clip(y0, 0, H - 1)
    y1 = np.clip(y1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1)
    x1 = np.clip(x1, 0, W - 1)

    top_left = img[:, y0[:, None], x0[None, :]]
    top_right = img[:, y0[:, None], x1[None, :]]
    bot_left = img[:, y1[:, None], x0[None, :]]
    bot_right = img[:, y1[:, None], x1[None, :]]

    top = top_left * (1.0 - wx) + top_right * wx
    bot = bot_left * (1.0 - wx) + bot_right * wx
    out = top * (1.0 - wy) + bot * wy

    return np.clip(out, 0.0, 1.0).astype(np.float32)