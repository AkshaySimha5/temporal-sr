import time
import numpy as np

from temporal_sr.metrics.image_quality import compute_psnr, compute_ssim
from temporal_sr.nn.losses import CharbonnierLoss, MSELoss
from temporal_sr.nn.optimizers import Adam
from temporal_sr.nn.sisr import SISRNet


def extract_random_patches(
    lr_frames: np.ndarray,
    hr_frames: np.ndarray,
    scale: int,
    patch_size_lr: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Samples aligned (LR, HR) patches from [T, C, H, W] sequences.
    """
    T, C, lr_H, lr_W = lr_frames.shape
    patch_size_hr = patch_size_lr * scale
    if patch_size_lr > lr_H or patch_size_lr > lr_W:
        raise ValueError(
            f"patch_size_lr ({patch_size_lr}) exceeds LR frame dimensions ({lr_H}, {lr_W})."
        )

    lr_batch = np.empty((batch_size, C, patch_size_lr, patch_size_lr), dtype=np.float32)
    hr_batch = np.empty((batch_size, C, patch_size_hr, patch_size_hr), dtype=np.float32)

    frame_indices = rng.integers(0, T, size=batch_size)
    ys = rng.integers(0, lr_H - patch_size_lr + 1, size=batch_size)
    xs = rng.integers(0, lr_W - patch_size_lr + 1, size=batch_size)

    for i in range(batch_size):
        t, y, x = int(frame_indices[i]), int(ys[i]), int(xs[i])
        lr_batch[i] = lr_frames[t, :, y : y + patch_size_lr, x : x + patch_size_lr]
        hy, hx = y * scale, x * scale
        hr_batch[i] = hr_frames[t, :, hy : hy + patch_size_hr, hx : hx + patch_size_hr]

    return lr_batch, hr_batch


def train_sisr(
    model: SISRNet,
    lr_frames: np.ndarray,
    hr_frames: np.ndarray,
    steps: int = 200,
    batch_size: int = 8,
    patch_size_lr: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
    log_every: int = 50,
) -> list[float]:
    """Trains SISRNet on random aligned patches and returns per-step Charbonnier loss."""
    rng = np.random.default_rng(seed)
    #loss_fn = CharbonnierLoss(eps=1e-3)
    loss_fn = MSELoss()
    optimizer = Adam(model.params_and_grads, lr=lr)

    history: list[float] = []
    for step in range(1, steps + 1):
        lr_batch, hr_batch = extract_random_patches(
            lr_frames, hr_frames, model.scale, patch_size_lr, batch_size, rng
        )
        pred = model.forward(lr_batch)
        loss = loss_fn.forward(pred, hr_batch)
        history.append(loss)

        grad = loss_fn.backward(pred, hr_batch)
        model.backward(grad)
        progress = step / steps
        optimizer.lr = lr * 0.5 * (1.0 + np.cos(np.pi * progress))
        optimizer.step()

        if log_every > 0 and (step % log_every == 0 or step == 1):
            print(f"step {step:4d}/{steps} | loss: {loss:.5f}")

    return history


def evaluate_sisr(
    model: SISRNet,
    lr_frames: np.ndarray,
    hr_frames: np.ndarray,
) -> dict[str, float]:
    """
    Evaluates SISRNet on full frames, measuring inference latency independently
    of PSNR/SSIM computation.
    """
    T = len(lr_frames)

    t0 = time.perf_counter()
    preds = [
        np.clip(model.forward(lr_frames[t : t + 1])[0], 0.0, 1.0)
        for t in range(T)
    ]
    recon_ms = (time.perf_counter() - t0) * 1000.0 / T

    psnrs = [compute_psnr(preds[t], hr_frames[t]) for t in range(T)]
    ssims = [compute_ssim(preds[t], hr_frames[t]) for t in range(T)]

    return {
        "psnr_db": round(sum(psnrs) / T, 2),
        "ssim": round(sum(ssims) / T, 4),
        "recon_ms_per_frame": round(recon_ms, 3),
    }