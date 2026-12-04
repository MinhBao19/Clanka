from dataclasses import dataclass
from enum import Enum
from collections.abc import Mapping
from types import MappingProxyType
from numbers import Real, Integral

import numpy as np

from robotsim.kinematics.types import Pose
from robotsim.kinematics.exceptions import (
    KinematicsValidationError,
)


class IKStatus(str, Enum):

    CONVERGED = "converged"

    MAX_ITERATIONS = "max_iterations"

    STALLED = "stalled"


class IKMode(str, Enum):

    POSITION = "position"

    ORIENTATION = "orientation"

    POSE = "pose"


@dataclass(frozen=True, slots=True)
class IKOptions:

    mode: IKMode = IKMode.POSE

    max_iterations: int = 150

    position_tolerance: float = 1e-4

    orientation_tolerance: float = 1e-3

    position_weight: float = 1.0

    orientation_weight: float = 0.5

    damping: float = 0.01

    max_joint_step: float = 0.2

    minimum_step: float = 1e-9

    max_backtracking_steps: int = 12

    def __post_init__(self):

        try:

            mode = IKMode(self.mode)

        except ValueError as exc:

            raise KinematicsValidationError(
                f"Invalid IK mode: {self.mode}"
            ) from exc

        object.__setattr__(
            self,
            "mode",
            mode,
        )

        for name in (
            "max_iterations",
            "max_backtracking_steps",
        ):

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 1
            ):

                raise KinematicsValidationError(
                    f"{name} must be a positive integer"
                )

        for name in (
            "position_tolerance",
            "orientation_tolerance",
            "position_weight",
            "orientation_weight",
            "damping",
            "max_joint_step",
            "minimum_step",
        ):

            value = getattr(self, name)

            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value <= 0
            ):

                raise KinematicsValidationError(
                    f"{name} must be finite and positive"
                )

        if self.minimum_step >= self.max_joint_step:

            raise KinematicsValidationError(
                "minimum_step must be smaller "
                "than max_joint_step"
            )


@dataclass(frozen=True, slots=True)
class IKIteration:

    iteration: int

    position_error: float

    orientation_error: float

    weighted_error: float

    step_norm: float


@dataclass(frozen=True, slots=True)
class IKResult:

    robot_name: str

    body_name: str

    reference_body: str | None

    status: IKStatus

    mode: IKMode

    target: Pose

    achieved: Pose

    tool: Pose

    joint_positions: Mapping[str, float]

    iterations: int

    position_error: float

    orientation_error: float

    weighted_error: float

    elapsed_seconds: float

    snapshot_time: float

    history: tuple[IKIteration, ...]

    def __post_init__(self):

        object.__setattr__(
            self,
            "joint_positions",
            MappingProxyType(
                dict(self.joint_positions)
            ),
        )

    @property
    def success(self) -> bool:

        return self.status == IKStatus.CONVERGED

    @property
    def elapsed_ms(self) -> float:

        return self.elapsed_seconds * 1000.0
