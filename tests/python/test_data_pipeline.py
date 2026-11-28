import numpy as np
from temporal_sr.data.scenes.moving_shapes import render_moving_shapes_sequence
from temporal_sr.data.degradation.downsample import downsample_box, get_jitter_offsets


def test_sequence_shapes_and_ranges():
    hr, mv = render_moving_shapes_sequence(num_frames=10, height=128, width=128)
    lr = downsample_box(hr, scale=2)
    jitters = get_jitter_offsets(10)

    assert hr.shape == (10, 3, 128, 128)
    assert mv.shape == (10, 2, 128, 128)
    assert lr.shape == (10, 3, 64, 64)
    assert jitters.shape == (10, 2)
    assert hr.min() >= 0.0 and hr.max() <= 1.0


def test_backward_motion_vector_sign():
    hr, mv = render_moving_shapes_sequence(num_frames=5, height=128, width=128)
    # Frame 0 should have zero motion everywhere
    assert np.all(mv[0] == 0.0)
    # In frame 1, the square moved right (+2.5), so backward dx should be -2.5
    assert np.isclose(mv[1, 0].min(), -2.5)