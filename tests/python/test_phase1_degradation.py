import numpy as np
import pytest
from temporal_sr.data.config import DegradationConfig
from temporal_sr.data.degradation.downsample import (
    degrade_sequence,
    downsample_box,
    downsample_gaussian,
    get_jitter_offsets,
    halton_sequence,
)


def test_halton_determinism_and_known_values():
    # Base 2: 1/2, 1/4, 3/4, 1/8
    assert np.isclose(halton_sequence(1, 2), 0.5)
    assert np.isclose(halton_sequence(2, 2), 0.25)
    assert np.isclose(halton_sequence(3, 2), 0.75)
    # Base 3: 1/3, 2/3, 1/9
    assert np.isclose(halton_sequence(1, 3), 1.0 / 3.0)
    assert np.isclose(halton_sequence(2, 3), 2.0 / 3.0)

    j1 = get_jitter_offsets(10, cycle=8, bases=(2, 3))
    j2 = get_jitter_offsets(10, cycle=8, bases=(2, 3))
    assert np.array_equal(j1, j2)
    assert j1.min() >= -0.5 and j1.max() < 0.5
    # Cycle repeats at frame 8 == frame 0
    assert np.allclose(j1[0], j1[8])


def test_box_downsampling_analytical():
    # 1x1x4x4 with known 2x2 quadrants: 0.0, 0.4, 0.8, 1.0
    hr = np.zeros((1, 1, 4, 4), dtype=np.float32)
    hr[0, 0, 0:2, 0:2] = 0.0
    hr[0, 0, 0:2, 2:4] = 0.4
    hr[0, 0, 2:4, 0:2] = 0.8
    hr[0, 0, 2:4, 2:4] = 1.0

    lr = downsample_box(hr, scale=2, jitter_offsets=None)
    expected = np.array([[[[0.0, 0.4], [0.8, 1.0]]]], dtype=np.float32)
    assert np.allclose(lr, expected, atol=1e-6)


def test_jitter_changes_sampling_positions():
    # Linear horizontal ramp: value(x) = x / 15.0
    W = 16
    ramp = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, None, None, :]
    hr = np.repeat(ramp, 16, axis=2)  # [1, 1, 16, 16]

    lr_zero = downsample_box(hr, scale=2, jitter_offsets=np.array([[0.0, 0.0]], dtype=np.float32))
    lr_pos = downsample_box(hr, scale=2, jitter_offsets=np.array([[0.25, 0.0]], dtype=np.float32))

    # Positive x-jitter shifts sampling right along an increasing ramp -> strictly higher interior values
    assert np.all(lr_pos[0, 0, :, 1:-1] > lr_zero[0, 0, :, 1:-1])

    # Same check for Gaussian downsampling
    g_zero = downsample_gaussian(hr, scale=2, sigma=1.0, kernel_size=5, jitter_offsets=np.array([[0.0, 0.0]]))
    g_pos = downsample_gaussian(hr, scale=2, sigma=1.0, kernel_size=5, jitter_offsets=np.array([[0.25, 0.0]]))
    assert np.all(g_pos[0, 0, :, 2:-2] > g_zero[0, 0, :, 2:-2])


def test_gaussian_preserves_constant_image_and_boundaries():
    hr = np.full((2, 3, 16, 16), 0.42, dtype=np.float32)
    cfg = DegradationConfig(method="gaussian", scale=2, use_jitter=True, gaussian_sigma=1.2, gaussian_kernel_size=5)
    lr, jitter = degrade_sequence(hr, cfg)

    assert lr.shape == (2, 3, 8, 8)
    assert jitter.shape == (2, 2)
    assert np.allclose(lr, 0.42, atol=1e-5)


def test_invalid_degradation_inputs_raise():
    hr = np.zeros((2, 3, 15, 16), dtype=np.float32)  # 15 not divisible by 2
    with pytest.raises(ValueError):
        downsample_box(hr, scale=2)
    with pytest.raises(ValueError):
        downsample_gaussian(np.zeros((2, 3, 16, 16), dtype=np.float32), scale=2, kernel_size=4)
    with pytest.raises(ValueError):
        downsample_gaussian(np.zeros((2, 3, 16, 16), dtype=np.float32), scale=2, sigma=0.0)