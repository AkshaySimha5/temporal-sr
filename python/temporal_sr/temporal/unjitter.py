import numpy as np

from temporal_sr.baseline.bicubic import _resample_1d_at
from temporal_sr.baseline.nearest import _validate_upscale_inputs


def unjittered_source_coords(out_size: int, scale: int, jitter: float) -> np.ndarray:
    """
    LR source coordinate of every HR pixel center along one axis.

    LR sample i of a jittered frame was taken at HR position
        x_hr = (i + 0.5 + j) * scale - 0.5
    so solving for i gives the jitter-corrected mapping
        x_src = (x_dst + 0.5) / scale - 0.5 - j
    where j is the jitter in LR pixel units.
    """
    return (np.arange(out_size, dtype=np.float32) + 0.5) / scale - 0.5 - np.float32(jitter)


def _validate_jitter(jitter: np.ndarray) -> np.ndarray:
    jitter = np.asarray(jitter, dtype=np.float32)
    if jitter.shape != (2,) or not np.all(np.isfinite(jitter)):
        raise ValueError(f"jitter must be a finite (jx, jy) pair, got {jitter}")
    return jitter


def upscale_bicubic_unjittered(
    img: np.ndarray, jitter: np.ndarray, scale: int = 2
) -> np.ndarray:
    """
    Jitter-corrected Catmull-Rom upscaling of one [C, H, W] LR frame.

    Identical to upscale_bicubic when jitter is zero. This is the strongest
    single-frame baseline on jittered input, and the current-frame input to
    temporal accumulation.
    """
    _validate_upscale_inputs(img, scale)
    jx, jy = _validate_jitter(jitter)
    _, H, W = img.shape
    tmp = _resample_1d_at(img, unjittered_source_coords(W * scale, scale, jx), axis=2)
    out = _resample_1d_at(tmp, unjittered_source_coords(H * scale, scale, jy), axis=1)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def sample_confidence(
    lr_shape: tuple[int, int], jitter: np.ndarray, scale: int, sigma: float
) -> np.ndarray:
    """
    [H*scale, W*scale] Gaussian weight of the distance (in LR pixels) from each
    HR pixel center to the nearest LR sample actually taken this frame.

    Jitter moves the samples, so different HR pixels are well observed in
    different frames; weighting by proximity lets accumulation favour real
    observations over interpolated values.
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    jx, jy = _validate_jitter(jitter)
    H, W = lr_shape
    x = unjittered_source_coords(W * scale, scale, jx)
    y = unjittered_source_coords(H * scale, scale, jy)
    dx = x - np.clip(np.rint(x), 0, W - 1)
    dy = y - np.clip(np.rint(y), 0, H - 1)
    wx = np.exp(-(dx**2) / (2.0 * sigma**2))
    wy = np.exp(-(dy**2) / (2.0 * sigma**2))
    return (wy[:, None] * wx[None, :]).astype(np.float32)
