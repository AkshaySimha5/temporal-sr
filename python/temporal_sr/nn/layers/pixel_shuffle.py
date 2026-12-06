import numpy as np


class PixelShuffle:
    def __init__(self, upscale_factor: int = 2):
        if not isinstance(upscale_factor, int) or upscale_factor < 1:
            raise ValueError(f"upscale_factor must be an integer >= 1, got {upscale_factor}")
        self.r = upscale_factor

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D [N, C, H, W] tensor, got {x.shape}")
        N, C_in, H, W = x.shape
        r = self.r
        if C_in % (r * r) != 0:
            raise ValueError(f"Input channels ({C_in}) must be divisible by r^2 ({r * r}).")
        C_out = C_in // (r * r)
        return (
            x.reshape(N, C_out, r, r, H, W)
            .transpose(0, 1, 4, 2, 5, 3)
            .reshape(N, C_out, H * r, W * r)
        )

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        N, C_out, H_r, W_r = grad_out.shape
        r = self.r
        H, W = H_r // r, W_r // r
        return (
            grad_out.reshape(N, C_out, H, r, W, r)
            .transpose(0, 1, 3, 5, 2, 4)
            .reshape(N, C_out * r * r, H, W)
        )

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return []