import numpy as np


class LeakyReLU:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.where(self._mask, x, self.alpha * x).astype(np.float32)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("Call forward() before backward().")
        return np.where(self._mask, grad_out, self.alpha * grad_out).astype(np.float32)

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return []