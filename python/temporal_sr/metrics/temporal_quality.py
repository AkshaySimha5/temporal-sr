import numpy as np

from temporal_sr.temporal.warp import warp_backward


def _validate_sequence(frames: np.ndarray, name: str) -> None:
    if frames.ndim != 4 or frames.shape[0] < 2:
        raise ValueError(f"{name} must have shape [T >= 2, C, H, W], got {frames.shape}")
    if not np.all(np.isfinite(frames)):
        raise ValueError(f"{name} contains NaN or Inf values.")


def _validate_pair(pred: np.ndarray, target: np.ndarray) -> None:
    _validate_sequence(pred, "pred")
    _validate_sequence(target, "target")
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")


def _validate_mask(valid_mask: np.ndarray, frames: np.ndarray) -> None:
    T, _, H, W = frames.shape
    if valid_mask.shape != (T, H, W) or valid_mask.dtype != np.bool_:
        raise ValueError(f"valid_mask must be a bool array of shape ({T}, {H}, {W})")


def compute_warping_error(
    frames: np.ndarray, motion_vectors: np.ndarray, valid_mask: np.ndarray
) -> float:
    """
    No-reference stability: mean |frame_t - warp(frame_{t-1})| over valid pixels.

    Lower is steadier. Ground truth itself scores slightly above zero (sub-pixel
    warping of hard edges), and a blurry sequence scores well, so read this next
    to PSNR and the ground-truth value.
    """
    _validate_sequence(frames, "frames")
    _validate_mask(valid_mask, frames)
    total, count = 0.0, 0
    for t in range(1, len(frames)):
        warped, in_bounds = warp_backward(frames[t - 1], motion_vectors[t])
        mask = valid_mask[t] & in_bounds
        total += float(np.abs(frames[t] - warped).mean(axis=0)[mask].sum(dtype=np.float64))
        count += int(mask.sum())
    if count == 0:
        raise ValueError("No valid pixels to evaluate.")
    return total / count


def compute_flicker_error(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Reference-based stability: mean |(pred_t - pred_{t-1}) - (target_t - target_{t-1})|.

    Measures frame-to-frame change that is absent from the ground truth, such as
    jitter wobble. A constant (static) error contributes nothing.
    """
    _validate_pair(pred, target)
    err = pred.astype(np.float64) - target.astype(np.float64)
    return float(np.mean(np.abs(np.diff(err, axis=0))))


def compute_disocclusion_mae(
    pred: np.ndarray, target: np.ndarray, valid_mask: np.ndarray
) -> float:
    """
    Ghosting indicator: mean absolute error over pixels with no valid history
    (valid_mask False), excluding frame 0. Returns nan if there are none.
    """
    _validate_pair(pred, target)
    _validate_mask(valid_mask, pred)
    err = np.abs(pred.astype(np.float64) - target.astype(np.float64)).mean(axis=1)[1:]
    invalid = ~valid_mask[1:]
    return float(err[invalid].mean()) if invalid.any() else float("nan")
