import numpy as np


def compute_backward_motion_and_validity(
    object_ids: np.ndarray,
    velocities_by_id: dict[int, tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes exact backward optical flow and a per-pixel validity mask from
    known synthetic scene object IDs and per-frame translations.

    Backward Flow Convention:
        For a pixel at (x, y) in frame t, its corresponding location in frame t-1 is:
            (x_prev, y_prev) = (x + dx, y + dy)
        such that:
            previous(x + dx, y + dy) = current(x, y)

        Therefore, an object translating by (vx, vy) from frame t-1 to t has
        backward motion vector (dx, dy) = (-vx, -vy).

    Args:
        object_ids: [T, H, W] int32 array where 0 = static background and
            positive integers identify moving objects (higher ID occludes lower ID).
        velocities_by_id: Mapping from object_id -> (vx, vy) in HR pixels/frame.

    Returns:
        motion_vectors: [T, 2, H, W] float32, channel 0 = dx, channel 1 = dy.
        valid_mask: [T, H, W] bool, True where history correspondence is valid.
    """
    if object_ids.ndim != 3:
        raise ValueError(f"object_ids must have shape [T, H, W], got {object_ids.shape}")

    T, H, W = object_ids.shape
    motion_vectors = np.zeros((T, 2, H, W), dtype=np.float32)
    valid_mask = np.zeros((T, H, W), dtype=bool)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Frame 0 has no previous frame: motion is 0 and valid_mask remains all False.
    for t in range(1, T):
        curr_ids = object_ids[t]
        prev_ids = object_ids[t - 1]

        dx = np.zeros((H, W), dtype=np.float32)
        dy = np.zeros((H, W), dtype=np.float32)

        for obj_id, (vx, vy) in velocities_by_id.items():
            if obj_id == 0:
                continue
            mask = curr_ids == obj_id
            dx[mask] = -vx
            dy[mask] = -vy

        motion_vectors[t, 0] = dx
        motion_vectors[t, 1] = dy

        # Back-project (x, y) -> (x + dx, y + dy) in frame t-1
        prev_x = np.rint(xx + dx).astype(np.int32)
        prev_y = np.rint(yy + dy).astype(np.int32)

        in_bounds = (prev_x >= 0) & (prev_x < W) & (prev_y >= 0) & (prev_y < H)

        # Safe clipped lookup to check disocclusion (same object_id in frame t-1)
        safe_x = np.clip(prev_x, 0, W - 1)
        safe_y = np.clip(prev_y, 0, H - 1)
        same_object = prev_ids[safe_y, safe_x] == curr_ids

        valid_mask[t] = in_bounds & same_object

    return motion_vectors, valid_mask