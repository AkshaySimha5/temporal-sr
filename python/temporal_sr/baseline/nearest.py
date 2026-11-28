import numpy as np


def _validate_upscale_inputs(img: np.ndarray, scale: int) -> None:
    if not isinstance(img, np.ndarray) or img.ndim != 3:
        raise ValueError(f"img must be a 3D [C, H, W] numpy array, got {getattr(img, 'shape', type(img))}")
    if img.shape[1] < 1 or img.shape[2] < 1:
        raise ValueError(f"img spatial dimensions must be >= 1, got {img.shape}")
    if not np.all(np.isfinite(img)):
        raise ValueError("img contains NaN or Inf values.")
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        raise ValueError(f"scale must be an integer >= 1, got {scale}")


def upscale_nearest(img: np.ndarray, scale: int = 2) -> np.ndarray:
    """
    Nearest-neighbor upscaling for [C, H, W] float32 arrays.

    Coordinate convention:
        Pixel-center mapping x_src = floor((x_dst + 0.5) / scale), equivalent to
        repeating each input pixel into a scale x scale block.
    """
    _validate_upscale_inputs(img, scale)
    if scale == 1:
        return img.astype(np.float32, copy=True)
    return np.repeat(np.repeat(img, scale, axis=1), scale, axis=2).astype(np.float32)