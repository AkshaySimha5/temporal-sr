from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from temporal_sr.data.config import DatasetConfig
from temporal_sr.data.degradation.downsample import degrade_sequence
from temporal_sr.data.scenes.moving_shapes import render_scene

DATASET_FORMAT_VERSION = "1.0"
REQUIRED_KEYS = (
    "hr_frames",
    "lr_frames",
    "motion_vectors",
    "valid_mask",
    "jitter_offsets",
    "metadata_json",
)


@dataclass
class TemporalSRDataset:
    hr_frames: np.ndarray       # [T, 3, H, W] float32 in [0, 1]
    lr_frames: np.ndarray       # [T, 3, H//s, W//s] float32 in [0, 1]
    motion_vectors: np.ndarray  # [T, 2, H, W] float32, backward (dx, dy)
    valid_mask: np.ndarray      # [T, H, W] bool
    jitter_offsets: np.ndarray  # [T, 2] float32, LR pixel units
    config: DatasetConfig

    def validate(self) -> None:
        self.config.validate()
        T = self.config.scene.num_frames
        H = self.config.scene.height
        W = self.config.scene.width
        s = self.config.degradation.scale
        lr_H, lr_W = H // s, W // s

        expected = [
            ("hr_frames", self.hr_frames, (T, 3, H, W), np.float32),
            ("lr_frames", self.lr_frames, (T, 3, lr_H, lr_W), np.float32),
            ("motion_vectors", self.motion_vectors, (T, 2, H, W), np.float32),
            ("valid_mask", self.valid_mask, (T, H, W), np.bool_),
            ("jitter_offsets", self.jitter_offsets, (T, 2), np.float32),
        ]

        for name, arr, shape, dtype in expected:
            if not isinstance(arr, np.ndarray):
                raise ValueError(f"{name} must be a numpy.ndarray, got {type(arr)}")
            if arr.shape != shape:
                raise ValueError(f"{name} shape mismatch: expected {shape}, got {arr.shape}")
            if arr.dtype != dtype:
                raise ValueError(f"{name} dtype mismatch: expected {dtype}, got {arr.dtype}")

        if not np.all(np.isfinite(self.hr_frames)) or not np.all(np.isfinite(self.lr_frames)):
            raise ValueError("Frame arrays contain NaN or Inf values.")
        if self.hr_frames.min() < 0.0 or self.hr_frames.max() > 1.0:
            raise ValueError("hr_frames values must lie in [0.0, 1.0].")
        if self.lr_frames.min() < 0.0 or self.lr_frames.max() > 1.0:
            raise ValueError("lr_frames values must lie in [0.0, 1.0].")


def generate_dataset(config: DatasetConfig) -> TemporalSRDataset:
    """Generates a complete HR/LR/motion/jitter dataset from a DatasetConfig."""
    config.validate()
    hr_frames, motion_vectors, valid_mask = render_scene(config.scene)
    lr_frames, jitter_offsets = degrade_sequence(hr_frames, config.degradation)

    dataset = TemporalSRDataset(
        hr_frames=hr_frames,
        lr_frames=lr_frames,
        motion_vectors=motion_vectors,
        valid_mask=valid_mask,
        jitter_offsets=jitter_offsets,
        config=config,
    )
    dataset.validate()
    return dataset


def save_dataset(
    dataset: TemporalSRDataset,
    path: str | Path,
    compressed: bool = True,
) -> Path:
    """Saves a validated TemporalSRDataset to a .npz archive."""
    dataset.validate()
    out_path = Path(path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "format_version": DATASET_FORMAT_VERSION,
        "config": dataset.config.to_dict(),
    }
    metadata_json = np.array(json.dumps(metadata), dtype=np.str_)

    save_fn = np.savez_compressed if compressed else np.savez
    save_fn(
        out_path,
        hr_frames=dataset.hr_frames,
        lr_frames=dataset.lr_frames,
        motion_vectors=dataset.motion_vectors,
        valid_mask=dataset.valid_mask,
        jitter_offsets=dataset.jitter_offsets,
        metadata_json=metadata_json,
    )
    return out_path


def load_dataset(path: str | Path) -> TemporalSRDataset:
    """Loads and validates a TemporalSRDataset from a .npz archive."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {in_path}")

    with np.load(in_path, allow_pickle=False) as archive:
        missing = [k for k in REQUIRED_KEYS if k not in archive.files]
        if missing:
            raise ValueError(f"Dataset archive is missing required keys: {missing}")

        metadata = json.loads(str(archive["metadata_json"].item()))
        if "config" not in metadata:
            raise ValueError("Dataset metadata is missing 'config'.")

        config = DatasetConfig.from_dict(metadata["config"])
        dataset = TemporalSRDataset(
            hr_frames=archive["hr_frames"],
            lr_frames=archive["lr_frames"],
            motion_vectors=archive["motion_vectors"],
            valid_mask=archive["valid_mask"],
            jitter_offsets=archive["jitter_offsets"],
            config=config,
        )

    dataset.validate()
    return dataset