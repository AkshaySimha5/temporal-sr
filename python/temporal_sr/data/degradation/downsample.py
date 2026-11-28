import numpy as np
from temporal_sr.data.config import DegradationConfig


def halton_sequence(index: int, base: int) -> float:
    """Returns the 1-based index-th value of the Halton sequence in [0, 1)."""
    if index < 1:
        raise ValueError(f"index must be >= 1, got {index}")
    if base < 2:
        raise ValueError(f"base must be >= 2, got {base}")

    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def get_jitter_offsets(
    num_frames: int,
    cycle: int = 8,
    bases: tuple[int, int] = (2, 3),
) -> np.ndarray:
    """
    Generates deterministic [T, 2] sub-pixel sampling jitter offsets (jx, jy)
    in LR pixel units within [-0.5, 0.5) using Halton sequences.

    Note: Sampling jitter shifts the camera/sampling grid per frame and is
    conceptually independent of scene object motion.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if cycle < 1:
        raise ValueError(f"cycle must be >= 1, got {cycle}")

    offsets = np.zeros((num_frames, 2), dtype=np.float32)
    base_x, base_y = bases
    for t in range(num_frames):
        idx = (t % cycle) + 1
        offsets[t, 0] = halton_sequence(idx, base_x) - 0.5
        offsets[t, 1] = halton_sequence(idx, base_y) - 0.5
    return offsets


def _bilinear_sample_2d(img: np.ndarray, sample_x: np.ndarray, sample_y: np.ndarray) -> np.ndarray:
    """
    Bilinearly samples a [C, H, W] float32 image at 1D separable coordinate arrays
    sample_x [W_out] and sample_y [H_out], clamping out-of-bounds coordinates to edges.
    """
    _, H, W = img.shape

    x0 = np.floor(sample_x).astype(np.int32)
    y0 = np.floor(sample_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    wx = (sample_x - x0)[None, :]  # [1, W_out]
    wy = (sample_y - y0)[:, None]  # [H_out, 1]

    x0 = np.clip(x0, 0, W - 1)
    x1 = np.clip(x1, 0, W - 1)
    y0 = np.clip(y0, 0, H - 1)
    y1 = np.clip(y1, 0, H - 1)

    tl = img[:, y0[:, None], x0[None, :]]
    tr = img[:, y0[:, None], x1[None, :]]
    bl = img[:, y1[:, None], x0[None, :]]
    br = img[:, y1[:, None], x1[None, :]]

    top = tl * (1.0 - wx) + tr * wx
    bot = bl * (1.0 - wx) + br * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _gaussian_filter_2d(img: np.ndarray, sigma: float, kernel_size: int) -> np.ndarray:
    """
    Separable 2D Gaussian filter for a [C, H, W] float32 image using edge padding.
    """
    half = kernel_size // 2
    coords = np.arange(-half, half + 1, dtype=np.float32)
    kernel = np.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
    kernel = (kernel / np.sum(kernel)).astype(np.float32)

    # Horizontal pass
    pad_w = np.pad(img, ((0, 0), (0, 0), (half, half)), mode="edge")
    win_w = np.lib.stride_tricks.sliding_window_view(pad_w, kernel_size, axis=2)
    blur_w = np.tensordot(win_w, kernel, axes=([-1], [0]))

    # Vertical pass
    pad_h = np.pad(blur_w, ((0, 0), (half, half), (0, 0)), mode="edge")
    win_h = np.lib.stride_tricks.sliding_window_view(pad_h, kernel_size, axis=1)
    blur_hw = np.tensordot(win_h, kernel, axes=([-1], [0]))

    return blur_hw.astype(np.float32)


def _validate_hr_and_jitter(
    hr_frames: np.ndarray,
    scale: int,
    jitter_offsets: np.ndarray | None,
) -> np.ndarray:
    if hr_frames.ndim != 4:
        raise ValueError(f"hr_frames must have shape [T, C, H, W], got {hr_frames.shape}")
    if not isinstance(scale, int) or scale < 1:
        raise ValueError(f"scale must be an integer >= 1, got {scale}")

    T, _, H, W = hr_frames.shape
    if H % scale != 0 or W % scale != 0:
        raise ValueError(f"HR dimensions ({H}, {W}) must be divisible by scale {scale}")

    if jitter_offsets is None:
        return np.zeros((T, 2), dtype=np.float32)

    jitter = np.asarray(jitter_offsets, dtype=np.float32)
    if jitter.shape != (T, 2):
        raise ValueError(f"jitter_offsets must have shape ({T}, 2), got {jitter.shape}")
    return jitter


def downsample_box(
    hr_frames: np.ndarray,
    scale: int = 2,
    jitter_offsets: np.ndarray | None = None,
) -> np.ndarray:
    """
    Area/box downsampling: [T, C, H, W] -> [T, C, H//scale, W//scale].

    When jitter_offsets is provided (in LR pixel units), each frame's HR grid is
    shifted by (jx * scale, jy * scale) HR pixels via bilinear sampling before
    averaging each scale x scale area block. When jitter is zero, this reduces
    exactly to non-overlapping scale x scale block averaging.
    """
    jitter = _validate_hr_and_jitter(hr_frames, scale, jitter_offsets)
    T, C, H, W = hr_frames.shape
    out_H, out_W = H // scale, W // scale

    if np.all(jitter == 0.0):
        return (
            hr_frames.reshape(T, C, out_H, scale, out_W, scale)
            .mean(axis=(3, 5))
            .astype(np.float32)
        )

    base_x = np.arange(W, dtype=np.float32)
    base_y = np.arange(H, dtype=np.float32)
    lr_frames = np.zeros((T, C, out_H, out_W), dtype=np.float32)

    for t in range(T):
        jx_hr = float(jitter[t, 0]) * scale
        jy_hr = float(jitter[t, 1]) * scale
        shifted = _bilinear_sample_2d(hr_frames[t], base_x + jx_hr, base_y + jy_hr)
        lr_frames[t] = (
            shifted.reshape(C, out_H, scale, out_W, scale).mean(axis=(2, 4))
        )

    return np.clip(lr_frames, 0.0, 1.0).astype(np.float32)


def downsample_gaussian(
    hr_frames: np.ndarray,
    scale: int = 2,
    sigma: float = 1.0,
    kernel_size: int = 5,
    jitter_offsets: np.ndarray | None = None,
) -> np.ndarray:
    """
    Gaussian anti-aliased downsampling: [T, C, H, W] -> [T, C, H//scale, W//scale].

    Applies a configurable separable 2D Gaussian filter to each HR frame, then
    samples at pixel-center-aligned coordinates shifted by jitter_offsets (in LR
    pixel units):
        x_hr = (x_lr + 0.5 + jx) * scale - 0.5
        y_hr = (y_lr + 0.5 + jy) * scale - 0.5
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")

    jitter = _validate_hr_and_jitter(hr_frames, scale, jitter_offsets)
    T, C, H, W = hr_frames.shape
    out_H, out_W = H // scale, W // scale

    lr_x = np.arange(out_W, dtype=np.float32)
    lr_y = np.arange(out_H, dtype=np.float32)
    lr_frames = np.zeros((T, C, out_H, out_W), dtype=np.float32)

    for t in range(T):
        blurred = _gaussian_filter_2d(hr_frames[t], sigma=sigma, kernel_size=kernel_size)
        sample_x = (lr_x + 0.5 + float(jitter[t, 0])) * scale - 0.5
        sample_y = (lr_y + 0.5 + float(jitter[t, 1])) * scale - 0.5
        lr_frames[t] = _bilinear_sample_2d(blurred, sample_x, sample_y)

    return np.clip(lr_frames, 0.0, 1.0).astype(np.float32)


def degrade_sequence(
    hr_frames: np.ndarray,
    config: DegradationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies the configured degradation pipeline to [T, C, H, W] HR frames.

    Returns:
        lr_frames: [T, C, H//scale, W//scale] float32 in [0, 1]
        jitter_offsets: [T, 2] float32 in LR pixel units (zeros if use_jitter=False)
    """
    config.validate()
    T = hr_frames.shape[0]

    if config.use_jitter:
        jitter_offsets = get_jitter_offsets(
            num_frames=T,
            cycle=config.jitter_cycle,
            bases=config.jitter_bases,
        )
    else:
        jitter_offsets = np.zeros((T, 2), dtype=np.float32)

    if config.method == "box":
        lr_frames = downsample_box(hr_frames, scale=config.scale, jitter_offsets=jitter_offsets)
    else:
        lr_frames = downsample_gaussian(
            hr_frames,
            scale=config.scale,
            sigma=config.gaussian_sigma,
            kernel_size=config.gaussian_kernel_size,
            jitter_offsets=jitter_offsets,
        )

    return lr_frames, jitter_offsets