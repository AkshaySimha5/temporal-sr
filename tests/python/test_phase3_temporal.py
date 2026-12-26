import numpy as np
import pytest

from temporal_sr.baseline.bicubic import upscale_bicubic
from temporal_sr.data.config import DatasetConfig, DegradationConfig, SceneConfig
from temporal_sr.data.dataset import generate_dataset
from temporal_sr.data.degradation.downsample import downsample_box
from temporal_sr.metrics.image_quality import compute_psnr
from temporal_sr.metrics.temporal_quality import (
    compute_disocclusion_mae,
    compute_flicker_error,
    compute_warping_error,
)
from temporal_sr.temporal.accumulation import (
    AccumulationConfig,
    TemporalAccumulator,
    accumulate_sequence,
    neighborhood_bounds,
)
from temporal_sr.temporal.presets import CONFIDENCE_TAAU, MASK_EMA, NAIVE_EMA, PRESETS
from temporal_sr.temporal.unjitter import sample_confidence, upscale_bicubic_unjittered
from temporal_sr.temporal.warp import warp_backward


def _ramp(h: int, w: int) -> np.ndarray:
    """[1, H, W] linear ramp with different x and y slopes."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (0.2 + 0.01 * xx + 0.005 * yy)[None]


def _motion(h: int, w: int, dx: float, dy: float) -> np.ndarray:
    m = np.empty((2, h, w), dtype=np.float32)
    m[0], m[1] = dx, dy
    return m


def _psnr(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean([compute_psnr(p, t) for p, t in zip(pred, target)]))


@pytest.fixture(scope="module", params=["textured_gradient", "checkerboard"])
def ds(request):
    return generate_dataset(
        DatasetConfig(
            scene=SceneConfig(num_frames=12, background=request.param),
            degradation=DegradationConfig(method="box", scale=2, use_jitter=True),
        )
    )


# --- Unjitter ---------------------------------------------------------------


def test_unjitter_with_zero_jitter_matches_bicubic():
    img = np.random.default_rng(0).random((3, 9, 7), dtype=np.float32)
    np.testing.assert_array_equal(
        upscale_bicubic_unjittered(img, np.zeros(2), 2), upscale_bicubic(img, 2)
    )


@pytest.mark.parametrize("jitter", [(0.3, 0.0), (0.0, -0.4), (-0.25, 0.375)])
@pytest.mark.parametrize("scale", [2, 4])
def test_unjitter_recovers_linear_ramp(jitter, scale):
    """Box filtering and cubic interpolation both preserve ramps, so sign or unit
    errors in the jitter correction show up directly."""
    hr = _ramp(32, 48)
    j = np.array(jitter, dtype=np.float32)
    lr = downsample_box(hr[None], scale=scale, jitter_offsets=j[None])[0]

    m = 3 * scale  # skip clamped borders
    inner = (slice(None), slice(m, -m), slice(m, -m))
    np.testing.assert_allclose(
        upscale_bicubic_unjittered(lr, j, scale)[inner], hr[inner], atol=1e-5
    )
    assert np.abs(upscale_bicubic_unjittered(lr, -j, scale)[inner] - hr[inner]).max() > 1e-3


def test_sample_confidence_peaks_where_samples_land():
    # Jitter +0.25 LR px at 2x puts samples exactly on the odd HR columns/rows.
    c = sample_confidence((4, 4), np.array([0.25, 0.25]), scale=2, sigma=0.2)
    assert c.shape == (8, 8)
    np.testing.assert_allclose(c[1::2, 1::2], 1.0, atol=1e-6)
    assert c[0::2, 0::2].max() < 0.1


# --- Warp -------------------------------------------------------------------


@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
def test_warp_identity_and_integer_shift(method):
    prev = np.random.default_rng(1).random((3, 10, 12), dtype=np.float32)
    same, ok = warp_backward(prev, _motion(10, 12, 0, 0), method)
    np.testing.assert_allclose(same, prev, atol=1e-6)
    assert ok.all()

    # Content moved right 2 and down 1, so backward motion is (-2, -1).
    curr, ok = warp_backward(prev, _motion(10, 12, -2, -1), method)
    np.testing.assert_allclose(curr[:, 1:, 2:], prev[:, :-1, :-2], atol=1e-6)
    assert not ok[0].any() and not ok[:, :2].any() and ok[1:, 2:].all()


@pytest.mark.parametrize("method", ["bilinear", "bicubic"])
def test_warp_subpixel_is_exact_on_ramp(method):
    prev = _ramp(16, 16)
    out, _ = warp_backward(prev, _motion(16, 16, 0.3, -0.6), method)
    expected = prev + 0.01 * 0.3 - 0.005 * 0.6
    np.testing.assert_allclose(out[:, 3:-3, 3:-3], expected[:, 3:-3, 3:-3], atol=1e-5)


def test_warp_rejects_bad_input():
    with pytest.raises(ValueError):
        warp_backward(np.zeros((3, 4, 4), np.float32), np.zeros((2, 5, 4), np.float32))
    with pytest.raises(ValueError):
        warp_backward(np.zeros((3, 4, 4), np.float32), np.zeros((2, 4, 4), np.float32), "nope")


# --- Accumulation -----------------------------------------------------------


def _constant_steps(cfg, values, valid=None):
    acc = TemporalAccumulator(cfg, scale=2)
    motion = _motion(8, 8, 0, 0)
    outs = []
    for i, v in enumerate(values):
        lr = np.full((1, 4, 4), v, dtype=np.float32)
        mask = np.ones((8, 8), bool) if valid is None else valid[i]
        outs.append(acc.step(lr, np.zeros(2), motion, mask))
    return outs


def test_ema_matches_closed_form():
    outs = _constant_steps(AccumulationConfig(alpha=0.25), [0.0, 1.0, 1.0])
    np.testing.assert_allclose(outs[1], 0.25, atol=1e-6)
    np.testing.assert_allclose(outs[2], 0.4375, atol=1e-6)


def test_progressive_is_running_average_until_cap():
    values = [0.2, 0.8, 0.5, 0.9]
    outs = _constant_steps(AccumulationConfig(alpha=0.05, progressive=True), values)
    for i, out in enumerate(outs):
        np.testing.assert_allclose(out, np.mean(values[: i + 1]), atol=1e-6)


def test_invalid_pixels_use_current_frame_only():
    mask = np.ones((8, 8), bool)
    mask[2:5, 3:6] = False
    valid = [np.zeros((8, 8), bool), mask]
    out = _constant_steps(AccumulationConfig(alpha=0.1, use_valid_mask=True), [0.0, 1.0], valid)[1]
    np.testing.assert_allclose(out[:, ~mask], 1.0, atol=1e-6)
    np.testing.assert_allclose(out[:, mask], 0.1, atol=1e-6)


def test_clamping_discards_out_of_range_history():
    out = _constant_steps(AccumulationConfig(alpha=0.1, clamp_history=True), [0.0, 1.0])[1]
    np.testing.assert_allclose(out, 1.0, atol=1e-6)


def test_neighborhood_bounds_against_brute_force():
    lr = np.random.default_rng(2).random((2, 5, 6), dtype=np.float32)
    jitter = np.array([0.375, -0.3], dtype=np.float32)
    lo, hi = neighborhood_bounds(lr, jitter, 2)
    for y in range(10):
        for x in range(12):
            iy = int(np.clip(np.rint((y + 0.5) / 2 - 0.5 - jitter[1]), 0, 4))
            ix = int(np.clip(np.rint((x + 0.5) / 2 - 0.5 - jitter[0]), 0, 5))
            win = lr[:, max(iy - 1, 0) : iy + 2, max(ix - 1, 0) : ix + 2]
            np.testing.assert_array_equal(lo[:, y, x], win.min(axis=(1, 2)))
            np.testing.assert_array_equal(hi[:, y, x], win.max(axis=(1, 2)))


def test_missing_mask_and_bad_config_raise():
    with pytest.raises(ValueError):
        _acc = TemporalAccumulator(AccumulationConfig(use_valid_mask=True))
        _acc.step(np.zeros((1, 4, 4), np.float32), np.zeros(2), _motion(8, 8, 0, 0))
    with pytest.raises(ValueError):
        TemporalAccumulator(AccumulationConfig(alpha=0.0))


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_output_contract_and_determinism(ds, name):
    args = (ds.lr_frames, ds.jitter_offsets, ds.motion_vectors, PRESETS[name], ds.valid_mask)
    a = accumulate_sequence(*args)
    assert a.shape == ds.hr_frames.shape and a.dtype == np.float32
    assert a.min() >= 0.0 and a.max() <= 1.0
    np.testing.assert_array_equal(a, accumulate_sequence(*args))


# --- Temporal metrics -------------------------------------------------------


def test_temporal_metrics_analytic_values():
    target = np.zeros((3, 1, 6, 6), dtype=np.float32)
    motion = np.zeros((3, 2, 6, 6), dtype=np.float32)
    valid = np.ones((3, 6, 6), dtype=bool)
    valid[0] = False

    static_bias = target + 0.2
    assert compute_flicker_error(static_bias, target) == pytest.approx(0.0, abs=1e-9)
    assert compute_warping_error(static_bias, motion, valid) == pytest.approx(0.0, abs=1e-7)

    flicker = target.copy()
    flicker[1] = 0.1
    assert compute_flicker_error(flicker, target) == pytest.approx(0.1, abs=1e-6)
    assert compute_warping_error(flicker, motion, valid) == pytest.approx(0.1, abs=1e-6)

    assert np.isnan(compute_disocclusion_mae(flicker, target, valid))
    valid[1, 0, 0] = False
    assert compute_disocclusion_mae(flicker, target, valid) == pytest.approx(0.1, abs=1e-6)


# --- Phase 3 goal -----------------------------------------------------------


def test_temporal_beats_jitter_corrected_bicubic(ds):
    """The Phase 3 acceptance criterion, on both backgrounds."""

    def run(cfg):
        return accumulate_sequence(
            ds.lr_frames, ds.jitter_offsets, ds.motion_vectors, cfg, ds.valid_mask
        )

    single = np.stack(
        [upscale_bicubic_unjittered(lr, j) for lr, j in zip(ds.lr_frames, ds.jitter_offsets)]
    )
    full, mask, naive = run(CONFIDENCE_TAAU), run(MASK_EMA), run(NAIVE_EMA)

    base = _psnr(single, ds.hr_frames)
    assert _psnr(full, ds.hr_frames) > base + 0.3
    assert _psnr(mask, ds.hr_frames) > base
    assert compute_flicker_error(full, ds.hr_frames) < compute_flicker_error(single, ds.hr_frames)
    # Rejecting disoccluded history must remove ghosting.
    assert compute_disocclusion_mae(mask, ds.hr_frames, ds.valid_mask) < compute_disocclusion_mae(
        naive, ds.hr_frames, ds.valid_mask
    )


def test_phase3_visualizations_smoke(ds, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from temporal_sr.visualizations.temporal_viz import (
        plot_psnr_over_time,
        plot_temporal_comparison,
    )

    hr = ds.hr_frames[1]
    fig1 = plot_temporal_comparison(hr, {"a": hr * 0.9, "b": hr * 0.8}, (8, 8, 32), tmp_path / "c.png")
    fig2 = plot_psnr_over_time(
        {"scene": {"base": np.arange(4.0), "x": np.arange(4.0) + 1}}, "base", tmp_path / "p.png"
    )
    assert (tmp_path / "c.png").exists() and (tmp_path / "p.png").exists()
    plt.close(fig1)
    plt.close(fig2)
