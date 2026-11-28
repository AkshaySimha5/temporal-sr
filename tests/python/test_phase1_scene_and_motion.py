import numpy as np
import pytest
from temporal_sr.data.config import CircleSpec, SceneConfig, SquareSpec
from temporal_sr.data.scenes.moving_shapes import render_scene


def test_scene_determinism_and_ranges():
    cfg = SceneConfig(num_frames=5, height=64, width=64, background="checkerboard")
    hr1, mv1, vm1 = render_scene(cfg)
    hr2, mv2, vm2 = render_scene(cfg)

    assert np.array_equal(hr1, hr2)
    assert np.array_equal(mv1, mv2)
    assert np.array_equal(vm1, vm2)
    assert hr1.shape == (5, 3, 64, 64)
    assert mv1.shape == (5, 2, 64, 64)
    assert vm1.shape == (5, 64, 64)
    assert hr1.dtype == np.float32
    assert mv1.dtype == np.float32
    assert vm1.dtype == bool
    assert hr1.min() >= 0.0 and hr1.max() <= 1.0


def test_known_translation_and_static_background():
    # Single square moving by (+3.5, -1.25) px/frame
    cfg = SceneConfig(
        num_frames=3,
        height=64,
        width=64,
        square=SquareSpec(enabled=True, size=16.0, x0=10.0, y0=20.0, vx=3.5, vy=-1.25),
        circle=CircleSpec(enabled=False),
    )
    _, mv, vm = render_scene(cfg)

    # Frame 0: zero motion and all invalid
    assert np.all(mv[0] == 0.0)
    assert not np.any(vm[0])

    # Frame 1: interior of square at (x=18, y=24) must have backward flow (-3.5, +1.25)
    assert np.isclose(mv[1, 0, 24, 18], -3.5)
    assert np.isclose(mv[1, 1, 24, 18], 1.25)
    assert vm[1, 24, 18]

    # Static background pixel at (x=2, y=2) must have zero motion and valid history
    assert mv[1, 0, 2, 2] == 0.0
    assert mv[1, 1, 2, 2] == 0.0
    assert vm[1, 2, 2]


def test_disocclusion_marks_validity_mask_false():
    # Square moves right by +4 px/frame; pixels newly uncovered on its left edge
    # were occupied by the square in frame 0 and are background in frame 1 -> invalid.
    cfg = SceneConfig(
        num_frames=2,
        height=64,
        width=64,
        square=SquareSpec(enabled=True, size=16.0, x0=10.0, y0=10.0, vx=4.0, vy=0.0),
        circle=CircleSpec(enabled=False),
    )
    _, mv, vm = render_scene(cfg)

    # Pixel (x=11, y=15): was square in t=0, now background in t=1 -> disoccluded
    assert mv[1, 0, 15, 11] == 0.0
    assert not vm[1, 15, 11]


def test_invalid_scene_config_raises():
    with pytest.raises(ValueError):
        render_scene(SceneConfig(num_frames=0))
    with pytest.raises(ValueError):
        render_scene(SceneConfig(height=0, width=64))