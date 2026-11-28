from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class SquareSpec:
    enabled: bool = True
    size: float = 25.6          # HR pixels
    x0: float = 19.2            # Initial top-left x (supports subpixel floats)
    y0: float = 25.6            # Initial top-left y (supports subpixel floats)
    vx: float = 2.5             # Horizontal velocity (HR px/frame)
    vy: float = 1.5             # Vertical velocity (HR px/frame)


@dataclass(frozen=True)
class CircleSpec:
    enabled: bool = True
    radius: float = 15.36       # HR pixels
    x0: float = 99.84           # Initial center x (supports subpixel floats)
    y0: float = 44.8            # Initial center y (supports subpixel floats)
    vx: float = -2.0            # Horizontal velocity (HR px/frame)
    vy: float = 0.8             # Vertical velocity (HR px/frame)


@dataclass(frozen=True)
class SceneConfig:
    num_frames: int = 30
    height: int = 128
    width: int = 128
    background: Literal["textured_gradient", "checkerboard"] = "textured_gradient"
    checker_tile_size: int = 8
    square: SquareSpec = field(default_factory=SquareSpec)
    circle: CircleSpec = field(default_factory=CircleSpec)

    def validate(self) -> None:
        if self.num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {self.num_frames}")
        if self.height < 1 or self.width < 1:
            raise ValueError(f"height and width must be >= 1, got ({self.height}, {self.width})")
        if self.background not in ("textured_gradient", "checkerboard"):
            raise ValueError(f"Unsupported background: {self.background}")
        if self.checker_tile_size < 1:
            raise ValueError(f"checker_tile_size must be >= 1, got {self.checker_tile_size}")


@dataclass(frozen=True)
class DegradationConfig:
    method: Literal["box", "gaussian"] = "box"
    scale: int = 2
    use_jitter: bool = True
    jitter_cycle: int = 8
    jitter_bases: tuple[int, int] = (2, 3)
    gaussian_sigma: float = 1.0
    gaussian_kernel_size: int = 5

    def validate(self) -> None:
        if self.method not in ("box", "gaussian"):
            raise ValueError(f"Unsupported degradation method: {self.method}")
        if not isinstance(self.scale, int) or self.scale < 1:
            raise ValueError(f"scale must be an integer >= 1, got {self.scale}")
        if self.jitter_cycle < 1:
            raise ValueError(f"jitter_cycle must be >= 1, got {self.jitter_cycle}")
        if self.gaussian_sigma <= 0.0:
            raise ValueError(f"gaussian_sigma must be > 0, got {self.gaussian_sigma}")
        if self.gaussian_kernel_size < 1 or self.gaussian_kernel_size % 2 == 0:
            raise ValueError(
                f"gaussian_kernel_size must be a positive odd integer, got {self.gaussian_kernel_size}"
            )


@dataclass(frozen=True)
class DatasetConfig:
    scene: SceneConfig = field(default_factory=SceneConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)

    def validate(self) -> None:
        self.scene.validate()
        self.degradation.validate()
        if (
            self.scene.height % self.degradation.scale != 0
            or self.scene.width % self.degradation.scale != 0
        ):
            raise ValueError(
                f"Scene dimensions ({self.scene.height}, {self.scene.width}) must be "
                f"divisible by scale {self.degradation.scale}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetConfig":
        scene_d = data["scene"]
        deg_d = data["degradation"]
        return cls(
            scene=SceneConfig(
                num_frames=scene_d["num_frames"],
                height=scene_d["height"],
                width=scene_d["width"],
                background=scene_d["background"],
                checker_tile_size=scene_d["checker_tile_size"],
                square=SquareSpec(**scene_d["square"]),
                circle=CircleSpec(**scene_d["circle"]),
            ),
            degradation=DegradationConfig(
                method=deg_d["method"],
                scale=deg_d["scale"],
                use_jitter=deg_d["use_jitter"],
                jitter_cycle=deg_d["jitter_cycle"],
                jitter_bases=tuple(deg_d["jitter_bases"]),
                gaussian_sigma=deg_d["gaussian_sigma"],
                gaussian_kernel_size=deg_d["gaussian_kernel_size"],
            ),
        )