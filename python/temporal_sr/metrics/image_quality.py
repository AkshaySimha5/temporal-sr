import numpy as np


def _validate_image_pair(pred: np.ndarray, target: np.ndarray, max_val: float) -> None:
    if not isinstance(pred, np.ndarray) or not isinstance(target, np.ndarray):
        raise ValueError("pred and target must be numpy.ndarray instances.")
    if pred.ndim != 3 or target.ndim != 3:
        raise ValueError(f"Expected 3D [C, H, W] arrays, got {pred.shape} and {target.shape}")
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")
    if pred.size == 0:
        raise ValueError("Input arrays must not be empty.")
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(target)):
        raise ValueError("Input arrays must not contain NaN or Inf values.")
    if max_val <= 0.0:
        raise ValueError(f"max_val must be > 0, got {max_val}")


def compute_psnr(pred: np.ndarray, target: np.ndarray, max_val: float = 1.0) -> float:
    """
    Peak Signal-to-Noise Ratio (dB) for [C, H, W] images.

    Assumes image values lie in [0.0, max_val] (default [0.0, 1.0]).
    Returns float('inf') when pred and target are identical.
    """
    _validate_image_pair(pred, target, max_val)
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val ** 2) / mse))


def _gaussian_blur_2d(img: np.ndarray, window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Separable 2D Gaussian blur for [C, H, W] float64 arrays using reflect padding."""
    half = window_size // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()

    pad_w = np.pad(img, ((0, 0), (0, 0), (half, half)), mode="reflect")
    windows_w = np.lib.stride_tricks.sliding_window_view(pad_w, window_size, axis=2)
    blur_w = np.tensordot(windows_w, kernel, axes=([-1], [0]))

    pad_h = np.pad(blur_w, ((0, 0), (half, half), (0, 0)), mode="reflect")
    windows_h = np.lib.stride_tricks.sliding_window_view(pad_h, window_size, axis=1)
    blur_hw = np.tensordot(windows_h, kernel, axes=([-1], [0]))

    return blur_hw


def compute_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    max_val: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """
    Mean Structural Similarity Index (SSIM) across channels for [C, H, W] images.

    Assumes image values lie in [0.0, max_val] (default [0.0, 1.0]).
    Returns 1.0 when pred and target are identical.
    """
    _validate_image_pair(pred, target, max_val)
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError(f"window_size must be a positive odd integer, got {window_size}")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")

    x = pred.astype(np.float64)
    y = target.astype(np.float64)

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    mu_x = _gaussian_blur_2d(x, window_size, sigma)
    mu_y = _gaussian_blur_2d(y, window_size, sigma)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(_gaussian_blur_2d(x * x, window_size, sigma) - mu_x2, 0.0)
    sigma_y2 = np.maximum(_gaussian_blur_2d(y * y, window_size, sigma) - mu_y2, 0.0)
    sigma_xy = _gaussian_blur_2d(x * y, window_size, sigma) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)

    return float(np.mean(num / den))