from pathlib import Path
from typing import Literal

from math import isfinite, hypot
from re import fullmatch

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ConfigSection(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


class SimulationConfig(ConfigSection):
    name: str = "RobotSim"

    mode: Literal[
        "realtime",
        "accelerated",
        "fixed_step",
    ] = "realtime"

    timestep: float = Field(default=0.002, gt=0)
    realtime_factor: float = Field(default=1.0, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    random_seed: int = Field(default=42, ge=0)
    start_paused: bool = False


class PhysicsConfig(ConfigSection):
    backend: Literal["mujoco"] = "mujoco"

    gravity: tuple[float, float, float] = (
        0.0,
        0.0,
        -9.81,
    )

    integrator: Literal[
        "euler",
        "rk4",
        "implicit",
        "implicitfast",
    ] = "implicitfast"

    solver: Literal[
        "pgs",
        "cg",
        "newton",
    ] = "newton"

    solver_iterations: int = Field(default=100, gt=0)
    solver_tolerance: float = Field(default=1e-8, gt=0)


class RobotConfig(ConfigSection):

    name: str

    model_path: Path

    model_format: Literal[
        "mjcf",
        "urdf",
    ] = "mjcf"

    initial_keyframe: str | None = None

class SceneRobotConfig(RobotConfig):
    """Robot instance placed within a shared scene."""

    model_format: Literal["mjcf"] = "mjcf"

    position: tuple[float, float, float] = (
        0.0, 0.0, 0.0
    )

    orientation: tuple[float, float, float, float] = (
        0.0, 0.0, 0.0, 1.0
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):

        if not fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", value):
            raise ValueError(f"Invalid robot instance name: {value}")

        return value

    @field_validator("position")
    @classmethod
    def validate_position(cls, value):

        if not all(isfinite(x) for x in value):
            raise ValueError("Position must be finite")

        return value

    @field_validator("orientation")
    @classmethod
    def validate_orientation(cls, value):

        if not all(isfinite(x) for x in value):
            raise ValueError("Orientation must be finite")

        norm = hypot(*value)

        if norm < 1e-12 or not isfinite(norm):
            raise ValueError("Invalid orientation quaternion")

        return tuple(x / norm for x in value)


class SceneObjectConfig(ConfigSection):
    """Primitive physical object.

    Size conventions:
        box: full width, depth and height
        sphere: radius
        cylinder: radius and full height
        capsule: radius and cylindrical section length
    """

    name: str

    type: Literal[
        "box",
        "sphere",
        "cylinder",
        "capsule",
    ] = "box"

    size: tuple[float, ...]

    mass: float = Field(default=0.1, gt=0)

    dynamic: bool = True

    position: tuple[float, float, float] = (
        0.0, 0.0, 0.0
    )

    orientation: tuple[float, float, float, float] = (
        0.0, 0.0, 0.0, 1.0
    )

    color: tuple[float, float, float, float] = (
        0.8, 0.3, 0.2, 1.0
    )

    friction: tuple[float, float, float] = (
        1.0, 0.005, 0.0001
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):

        return SceneRobotConfig.validate_name(value)

    @field_validator("position")
    @classmethod
    def validate_position(cls, value):

        return SceneRobotConfig.validate_position(value)

    @field_validator("orientation")
    @classmethod
    def validate_orientation(cls, value):

        return SceneRobotConfig.validate_orientation(value)

    @field_validator("mass")
    @classmethod
    def validate_mass(cls, value):

        if not isfinite(value):
            raise ValueError("Mass must be finite")

        return value

    @field_validator("color")
    @classmethod
    def validate_color(cls, value):

        if not all(0.0 <= x <= 1.0 for x in value):
            raise ValueError("Color components must be in [0, 1]")

        return value

    @field_validator("friction")
    @classmethod
    def validate_friction(cls, value):

        if not all(isfinite(x) and x >= 0 for x in value):
            raise ValueError("Friction must be finite and non-negative")

        return value

    @model_validator(mode="after")
    def validate_geometry(self):

        dimensions = {
            "box": 3,
            "sphere": 1,
            "cylinder": 2,
            "capsule": 2,
        }

        expected = dimensions[self.type]

        if len(self.size) != expected:
            raise ValueError(
                f"{self.type} requires {expected} size values"
            )

        if not all(isfinite(x) and x > 0 for x in self.size):
            raise ValueError("Object dimensions must be finite and positive")

        return self


class EnvironmentConfig(ConfigSection):

    floor: bool = True

    floor_size: tuple[float, float] = (
        5.0, 5.0
    )

    floor_color: tuple[float, float, float, float] = (
        0.25, 0.30, 0.35, 1.0
    )

    floor_friction: tuple[float, float, float] = (
        1.0, 0.005, 0.0001
    )

    lighting: bool = True

    @field_validator("floor_size")
    @classmethod
    def validate_floor_size(cls, value):

        if not all(isfinite(x) and x > 0 for x in value):
            raise ValueError("Floor size must be finite and positive")

        return value

    @field_validator("floor_color")
    @classmethod
    def validate_floor_color(cls, value):

        return SceneObjectConfig.validate_color(value)

    @field_validator("floor_friction")
    @classmethod
    def validate_floor_friction(cls, value):

        return SceneObjectConfig.validate_friction(value)


class SceneConfig(ConfigSection):

    name: str = "workspace"

    robots: list[SceneRobotConfig] = Field(
        default_factory=list
    )

    objects: list[SceneObjectConfig] = Field(
        default_factory=list
    )

    environment: EnvironmentConfig = Field(
        default_factory=EnvironmentConfig
    )

    @model_validator(mode="after")
    def validate_scene(self):

        if not self.name.strip():
            raise ValueError("Scene name cannot be empty")

        names = [
            robot.name for robot in self.robots
        ] + [
            obj.name for obj in self.objects
        ]

        if len(names) != len(set(names)):
            raise ValueError("Scene entity names must be unique")

        reserved = {"world", "floor", "overhead"}

        if reserved.intersection(names):
            raise ValueError("Scene contains reserved entity names")

        return self

class RenderingConfig(ConfigSection):
    enabled: bool = False

    backend: Literal[
        "egl",
        "glfw",
        "osmesa",
    ] = "egl"

    width: int = Field(default=1280, gt=0)
    height: int = Field(default=720, gt=0)
    fps: float = Field(default=60, gt=0)


class ControlConfig(ConfigSection):
    frequency: float = Field(default=500, gt=0)

    default_mode: Literal[
        "position",
        "velocity",
        "torque",
    ] = "position"


class TelemetryConfig(ConfigSection):
    enabled: bool = True
    frequency: float = Field(default=20, gt=0)


class LoggingConfig(ConfigSection):
    level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    format: str = (
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )


class RobotSimConfig(ConfigSection):
    simulation: SimulationConfig = Field(
        default_factory=SimulationConfig
    )

    physics: PhysicsConfig = Field(
        default_factory=PhysicsConfig
    )

    robot: RobotConfig | None = None

    scene: SceneConfig | None = None

    rendering: RenderingConfig = Field(
        default_factory=RenderingConfig
    )

    control: ControlConfig = Field(
        default_factory=ControlConfig
    )

    telemetry: TelemetryConfig = Field(
        default_factory=TelemetryConfig
    )

    logging: LoggingConfig = Field(
        default_factory=LoggingConfig
    )
    
    @model_validator(mode="after")
    def validate_model_source(self):

        if (self.robot is None) == (self.scene is None):
            raise ValueError(
                "Specify exactly one of 'robot' or 'scene'"
            )

        return self
