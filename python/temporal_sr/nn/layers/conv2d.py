import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv2D:
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        seed: int | None = None,
    ):
        if in_channels < 1 or out_channels < 1:
            raise ValueError("in_channels and out_channels must be >= 1.")
        if kernel_size < 1 or stride < 1 or padding < 0:
            raise ValueError("Invalid kernel_size, stride, or padding.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        rng = np.random.default_rng(seed)
        # He (Kaiming) initialization scaled for LeakyReLU
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.weight = (
            rng.standard_normal((out_channels, in_channels, kernel_size, kernel_size)) * scale
        ).astype(np.float32)
        self.bias = np.zeros(out_channels, dtype=np.float32)

        self.grad_weight = np.zeros_like(self.weight)
        self.grad_bias = np.zeros_like(self.bias)
        self._cache: tuple | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [N, C_in, H, W] -> out: [N, C_out, H_out, W_out]"""
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected [N, {self.in_channels}, H, W], got {x.shape}")

        N, C, H, W = x.shape
        k, s, p = self.kernel_size, self.stride, self.padding

        x_pad = (
            np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")
            if p > 0
            else x
        )

        H_out = (H + 2 * p - k) // s + 1
        W_out = (W + 2 * p - k) // s + 1

        # im2col: [N, C, H_out, W_out, k, k] -> [N * H_out * W_out, C * k * k]
        windows = sliding_window_view(x_pad, (k, k), axis=(2, 3))[:, :, ::s, ::s, :, :]
        cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(N * H_out * W_out, C * k * k)

        w_mat = self.weight.reshape(self.out_channels, -1)
        out = cols @ w_mat.T + self.bias
        out = out.reshape(N, H_out, W_out, self.out_channels).transpose(0, 3, 1, 2)

        self._cache = (x.shape, cols, H_out, W_out)
        return out.astype(np.float32)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """grad_out: [N, C_out, H_out, W_out] -> grad_in: [N, C_in, H, W]"""
        if self._cache is None:
            raise RuntimeError("Call forward() before backward().")

        (N, C, H, W), cols, H_out, W_out = self._cache
        k, s, p = self.kernel_size, self.stride, self.padding

        grad_out_mat = grad_out.transpose(0, 2, 3, 1).reshape(
            N * H_out * W_out, self.out_channels
        )

        self.grad_bias = grad_out_mat.sum(axis=0).astype(np.float32)
        self.grad_weight = (grad_out_mat.T @ cols).reshape(self.weight.shape).astype(np.float32)

        # col2im for input gradient
        w_mat = self.weight.reshape(self.out_channels, -1)
        grad_cols = (grad_out_mat @ w_mat).reshape(N, H_out, W_out, C, k, k)
        grad_cols = grad_cols.transpose(0, 3, 1, 2, 4, 5)

        dx_pad = np.zeros((N, C, H + 2 * p, W + 2 * p), dtype=np.float32)
        for i in range(k):
            i_max = i + s * H_out
            for j in range(k):
                j_max = j + s * W_out
                dx_pad[:, :, i:i_max:s, j:j_max:s] += grad_cols[:, :, :, :, i, j]

        return dx_pad[:, :, p:-p, p:-p] if p > 0 else dx_pad

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.weight, self.grad_weight), (self.bias, self.grad_bias)]