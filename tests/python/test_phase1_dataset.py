from pathlib import Path
import numpy as np
import pytest

from temporal_sr.data.config import DatasetConfig, DegradationConfig, SceneConfig
from temporal_sr.data.dataset import generate_dataset, load_dataset, save_dataset


def test_dataset_round_trip_preserves_arrays_and_metadata(tmp_path: Path):
    cfg = DatasetConfig(
        scene=SceneConfig(num_frames=6, height=64, width=64, background="checkerboard"),
        degradation=DegradationConfig(
            method="gaussian",
            scale=2,
            use_jitter=True,
            gaussian_sigma=1.1,
            gaussian_kernel_size=5,
        ),
    )
    ds = generate_dataset(cfg)
    saved_path = save_dataset(ds, tmp_path / "sample_seq.npz", compressed=True)
    loaded = load_dataset(saved_path)

    assert loaded.config == ds.config
    assert np.array_equal(loaded.hr_frames, ds.hr_frames)
    assert np.array_equal(loaded.lr_frames, ds.lr_frames)
    assert np.array_equal(loaded.motion_vectors, ds.motion_vectors)
    assert np.array_equal(loaded.valid_mask, ds.valid_mask)
    assert np.array_equal(loaded.jitter_offsets, ds.jitter_offsets)


def test_load_dataset_rejects_missing_keys(tmp_path: Path):
    bad_path = tmp_path / "incomplete.npz"
    np.savez(bad_path, hr_frames=np.zeros((2, 3, 16, 16), dtype=np.float32))

    with pytest.raises(ValueError, match="missing required keys"):
        load_dataset(bad_path)


def test_load_dataset_rejects_corrupted_shapes(tmp_path: Path):
    cfg = DatasetConfig(
        scene=SceneConfig(num_frames=3, height=32, width=32),
        degradation=DegradationConfig(method="box", scale=2),
    )
    ds = generate_dataset(cfg)
    bad_path = tmp_path / "bad_shape.npz"
    save_dataset(ds, bad_path, compressed=False)

    # Corrupt lr_frames shape on disk
    with np.load(bad_path, allow_pickle=False) as arc:
        data = {k: arc[k] for k in arc.files}
    data["lr_frames"] = np.zeros((3, 3, 8, 8), dtype=np.float32)  # expected 16x16
    np.savez(bad_path, **data)

    with pytest.raises(ValueError, match="lr_frames shape mismatch"):
        load_dataset(bad_path)