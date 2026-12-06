import numpy as np


class CharbonnierLoss:
    """Smooth L1-like loss: mean(sqrt((pred - target)^2 + eps^2))."""

    def __init__(self, eps: float = 1e-3):
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.eps2 = eps * eps

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")
        diff = pred - target
        return float(np.mean(np.sqrt(diff * diff + self.eps2)))

    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")
        diff = pred - target
        return (diff / np.sqrt(diff * diff + self.eps2) / pred.size).astype(np.float32)

class MSELoss:
    """Mean Squared Error loss: mean((pred - target)^2). Directly optimizes PSNR."""

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")
        diff = pred - target
        return float(np.mean(diff * diff))

    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} != target {target.shape}")
        return (2.0 * (pred - target) / pred.size).astype(np.float32)