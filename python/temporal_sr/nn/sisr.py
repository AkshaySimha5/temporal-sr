import numpy as np

#from temporal_sr.baseline.bilinear import upscale_bicubic
from temporal_sr.baseline.bicubic import upscale_bicubic
from temporal_sr.nn.activations import LeakyReLU
from temporal_sr.nn.layers.conv2d import Conv2D
from temporal_sr.nn.layers.pixel_shuffle import PixelShuffle


class SISRNet:
    """
    Single-Image Super-Resolution CNN using PixelShuffle and bilinear residual skip.
    Input:  [N, 3, H, W] float32 in [0, 1]
    Output: [N, 3, H*scale, W*scale] float32
    """

    def __init__(
        self,
        scale: int = 2,
        hidden_channels: int = 16,
        residual: bool = True,
        seed: int = 42,
    ):
        self.scale = scale
        self.residual = residual
        out_ch = 3 * (scale * scale)

        self.layers = [
            Conv2D(3, hidden_channels, kernel_size=3, padding=1, seed=seed),
            LeakyReLU(0.1),
            Conv2D(hidden_channels, hidden_channels, kernel_size=3, padding=1, seed=seed + 1),
            LeakyReLU(0.1),
            Conv2D(hidden_channels, out_ch, kernel_size=3, padding=1, seed=seed + 2),
            PixelShuffle(upscale_factor=scale),
        ]

        # Scale down final layer weights so initial residual is near zero
        if residual:
            #self.layers[-2].weight *= 0.1
            # Start near-zero so step 0 matches the Bicubic baseline cleanly
            self.layers[-2].weight *= 0.01

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)

        if self.residual:
            #base = np.stack([upscale_bilinear(img, scale=self.scale) for img in x], axis=0)
            base = np.stack([upscale_bicubic(img, scale=self.scale) for img in x], axis=0)
            out = base + out

        return out.astype(np.float32)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        grad = grad_out
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        items: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in self.layers:
            items.extend(layer.params_and_grads())
        return items