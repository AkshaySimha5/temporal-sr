import numpy as np
from temporal_sr.data.config import CircleSpec, SceneConfig, SquareSpec
from temporal_sr.data.motion.flow import compute_backward_motion_and_validity


def _render_background(config: SceneConfig, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    H, W = config.height, config.width
    if config.background == "checkerboard":
        tile = config.checker_tile_size
        checker = (((xx // tile) + (yy // tile)) % 2).astype(np.float32)
        val = 0.15 + 0.55 * checker
        return np.stack([val, val, val], axis=0).astype(np.float32)

    # Default: "textured_gradient"
    wave = 0.5 + 0.5 * np.sin((xx * 0.25) + (yy * 0.18))
    grad_x = xx / max(W - 1, 1)
    grad_y = yy / max(H - 1, 1)
    return np.stack(
        [
            0.12 + 0.20 * wave + 0.10 * grad_x,
            0.15 + 0.18 * wave + 0.10 * grad_y,
            0.20 + 0.15 * wave,
        ],
        axis=0,
    ).astype(np.float32)


def render_scene(config: SceneConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Renders a deterministic high-resolution synthetic sequence along with exact
    backward motion vectors and per-pixel validity masks.

    Returns:
        hr_frames: [T, 3, H, W] float32 in [0, 1]
        motion_vectors: [T, 2, H, W] float32, backward (dx, dy) from t to t-1
        valid_mask: [T, H, W] bool, True where history pixel is valid
    """
    config.validate()
    T, H, W = config.num_frames, config.height, config.width

    hr_frames = np.zeros((T, 3, H, W), dtype=np.float32)
    object_ids = np.zeros((T, H, W), dtype=np.int32)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = _render_background(config, xx, yy)

    sq = config.square
    cir = config.circle

    velocities_by_id: dict[int, tuple[float, float]] = {0: (0.0, 0.0)}
    if sq.enabled:
        velocities_by_id[1] = (sq.vx, sq.vy)
    if cir.enabled:
        velocities_by_id[2] = (cir.vx, cir.vy)

    for t in range(T):
        frame = bg.copy()
        obj_id_map = np.zeros((H, W), dtype=np.int32)

        # Layer 1: Moving shaded square (supports subpixel position)
        if sq.enabled:
            sx = sq.x0 + sq.vx * t
            sy = sq.y0 + sq.vy * t
            sq_mask = (xx >= sx) & (xx < sx + sq.size) & (yy >= sy) & (yy < sy + sq.size)

            u = np.clip((xx - sx) / max(sq.size, 1e-6), 0.0, 1.0)
            v = np.clip((yy - sy) / max(sq.size, 1e-6), 0.0, 1.0)
            frame[0, sq_mask] = 0.65 + 0.30 * u[sq_mask]
            frame[1, sq_mask] = 0.20 + 0.25 * v[sq_mask]
            frame[2, sq_mask] = 0.18
            obj_id_map[sq_mask] = 1

        # Layer 2: Moving shaded circle (occludes square when overlapping)
        if cir.enabled:
            cx = cir.x0 + cir.vx * t
            cy = cir.y0 + cir.vy * t
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            cir_mask = dist2 <= (cir.radius ** 2)

            shade = 1.0 - 0.45 * np.sqrt(np.clip(dist2 / max(cir.radius ** 2, 1e-6), 0.0, 1.0))
            frame[0, cir_mask] = 0.15 * shade[cir_mask]
            frame[1, cir_mask] = 0.75 * shade[cir_mask]
            frame[2, cir_mask] = 0.95 * shade[cir_mask]
            obj_id_map[cir_mask] = 2

        hr_frames[t] = np.clip(frame, 0.0, 1.0)
        object_ids[t] = obj_id_map

    motion_vectors, valid_mask = compute_backward_motion_and_validity(
        object_ids=object_ids,
        velocities_by_id=velocities_by_id,
    )
    return hr_frames, motion_vectors, valid_mask


def render_moving_shapes_sequence(
    num_frames: int = 30,
    height: int = 256,
    width: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Backward-compatible wrapper returning (hr_frames, motion_vectors)
    with resolution-proportional defaults.
    """
    cfg = SceneConfig(
        num_frames=num_frames,
        height=height,
        width=width,
        background="textured_gradient",
        square=SquareSpec(
            size=width * 0.20,
            x0=width * 0.15,
            y0=height * 0.20,
            vx=2.5,
            vy=1.5,
        ),
        circle=CircleSpec(
            radius=width * 0.12,
            x0=width * 0.78,
            y0=height * 0.35,
            vx=-2.0,
            vy=0.8,
        ),
    )
    hr_frames, motion_vectors, _ = render_scene(cfg)
    return hr_frames, motion_vectors