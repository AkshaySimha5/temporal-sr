import numpy as np
from temporal_sr.baseline.nearest import _validate_upscale_inputs


def _cubic_weights(t: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Keys / Catmull-Rom cubic interpolation kernel (a = -0.5) for distance t."""
    abs_t = np.abs(t)
    abs_t2 = abs_t * abs_t
    abs_t3 = abs_t2 * abs_t

    w = np.zeros_like(abs_t, dtype=np.float32)
    mask1 = abs_t <= 1.0
    mask2 = (abs_t > 1.0) & (abs_t < 2.0)

    w[mask1] = (a + 2.0) * abs_t3[mask1] - (a + 3.0) * abs_t2[mask1] + 1.0
    w[mask2] = (
        a * abs_t3[mask2]
        - 5.0 * a * abs_t2[mask2]
        + 8.0 * a * abs_t[mask2]
        - 4.0 * a
    )
    return w


def _resample_1d_at(arr: np.ndarray, coords: np.ndarray, axis: int) -> np.ndarray:
    """Cubic resampling of arr along one axis at arbitrary float32 source coordinates."""
    in_size = arr.shape[axis]
    out_size = coords.shape[0]
    base = np.floor(coords).astype(np.int32)

    offsets = np.array([-1, 0, 1, 2], dtype=np.int32)[:, None]
    indices = np.clip(base[None, :] + offsets, 0, in_size - 1)
    weights = _cubic_weights(coords[None, :] - (base[None, :] + offsets))
    weights /= np.sum(weights, axis=0, keepdims=True)

    gathered = np.take(arr, indices, axis=axis)
    w_shape = [1] * gathered.ndim
    w_shape[axis] = 4
    w_shape[axis + 1] = out_size
    return np.sum(gathered * weights.reshape(w_shape), axis=axis)


def _resample_1d(arr: np.ndarray, out_size: int, axis: int, scale: int) -> np.ndarray:
    coords = (np.arange(out_size, dtype=np.float32) + 0.5) / scale - 0.5
    return _resample_1d_at(arr, coords, axis)


def upscale_bicubic(img: np.ndarray, scale: int = 2) -> np.ndarray:
    """
    Separable Catmull-Rom bicubic upscaling for [C, H, W] float32 arrays.

    Coordinate convention:
        Pixel-center mapping (align_corners=False) with 4-tap Keys cubic kernel
        (a = -0.5) and edge-clamped boundary indices. Output is clipped to [0, 1].
    """
    _validate_upscale_inputs(img, scale)
    if scale == 1:
        return np.clip(img, 0.0, 1.0).astype(np.float32, copy=True)

    _, H, W = img.shape
    tmp = _resample_1d(img, W * scale, axis=2, scale=scale)
    out = _resample_1d(tmp, H * scale, axis=1, scale=scale)
    return np.clip(out, 0.0, 1.0).astype(np.float32)