import numpy as np
from temporal_sr.nn.activations import LeakyReLU
from temporal_sr.nn.layers.conv2d import Conv2D
from temporal_sr.nn.layers.pixel_shuffle import PixelShuffle


def _numerical_grad(fn, arr: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    grad = np.zeros_like(arr, dtype=np.float32)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(arr[idx])
        arr[idx] = orig + eps
        pos = fn()
        arr[idx] = orig - eps
        neg = fn()
        arr[idx] = orig
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


def test_conv2d_gradients_match_numerical():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 3, 5, 5)).astype(np.float32)
    conv = Conv2D(3, 4, kernel_size=3, stride=1, padding=1, seed=7)
    upstream = rng.standard_normal((2, 4, 5, 5)).astype(np.float32)

    def scalar_loss() -> float:
        return float(np.sum(conv.forward(x) * upstream))

    conv.forward(x)
    grad_x = conv.backward(upstream)

    num_grad_x = _numerical_grad(scalar_loss, x)
    num_grad_w = _numerical_grad(scalar_loss, conv.weight)
    num_grad_b = _numerical_grad(scalar_loss, conv.bias)

    assert np.allclose(grad_x, num_grad_x, atol=1e-3, rtol=1e-2)
    assert np.allclose(conv.grad_weight, num_grad_w, atol=1e-3, rtol=1e-2)
    assert np.allclose(conv.grad_bias, num_grad_b, atol=1e-3, rtol=1e-2)


def test_pixel_shuffle_forward_and_backward():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 12, 4, 4)).astype(np.float32)
    ps = PixelShuffle(upscale_factor=2)
    upstream = rng.standard_normal((2, 3, 8, 8)).astype(np.float32)

    out = ps.forward(x)
    assert out.shape == (2, 3, 8, 8)

    grad_x = ps.backward(upstream)
    num_grad_x = _numerical_grad(lambda: float(np.sum(ps.forward(x) * upstream)), x)
    assert np.allclose(grad_x, num_grad_x, atol=1e-3, rtol=1e-2)


def test_leaky_relu_gradients():
    # Avoid values near 0 where finite differences cross the kink
    x = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32).reshape(1, 1, 2, 2)
    act = LeakyReLU(alpha=0.1)
    upstream = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32).reshape(1, 1, 2, 2)

    act.forward(x)
    grad_x = act.backward(upstream)
    num_grad_x = _numerical_grad(lambda: float(np.sum(act.forward(x) * upstream)), x)
    assert np.allclose(grad_x, num_grad_x, atol=1e-3, rtol=1e-2)