from dataclasses import dataclass
from collections.abc import Sequence
from numbers import Real

import numpy as np

from robotsim.kinematics.exceptions import (
    KinematicsValidationError,
)


Vector3 = tuple[float, float, float]

Quaternion = tuple[float, float, float, float]

JointValue = float | Sequence[float]


def validate_vector(
    value: Sequence[float],
    size: int,
    name: str,
) -> tuple[float, ...]:

    try:
        values = tuple(value)

    except TypeError as exc:
        raise KinematicsValidationError(
            f"{name} must be a sequence"
        ) from exc

    if len(values) != size:
        raise KinematicsValidationError(
            f"{name} must contain {size} elements"
        )

    if any(
        isinstance(item, (bool, np.bool_))
        or not isinstance(item, Real)
        for item in values
    ):
        raise KinematicsValidationError(
            f"{name} must contain real numbers"
        )

    array = np.asarray(
        values,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(array)):
        raise KinematicsValidationError(
            f"{name} contains non-finite values"
        )

    return tuple(float(item) for item in array)


@dataclass(frozen=True, slots=True)
class Pose:
    """
    Rigid-body pose.

    Position:
        Metres.

    Orientation:
        Unit quaternion in XYZW order.
    """

    position: Vector3 = (0.0, 0.0, 0.0)

    orientation: Quaternion = (
        0.0,
        0.0,
        0.0,
        1.0,
    )

    def __post_init__(self):

        position = validate_vector(
            self.position,
            3,
            "Position",
        )

        orientation = validate_vector(
            self.orientation,
            4,
            "Orientation",
        )

        quaternion = np.asarray(
            orientation,
            dtype=np.float64,
        )

        norm = np.linalg.norm(quaternion)

        if not np.isfinite(norm) or norm < 1e-12:
            raise KinematicsValidationError(
                "Orientation quaternion has invalid norm"
            )

        quaternion /= norm

        object.__setattr__(
            self,
            "position",
            position,
        )

        object.__setattr__(
            self,
            "orientation",
            tuple(float(value) for value in quaternion),
        )

    @classmethod
    def identity(cls) -> "Pose":

        return cls()


@dataclass(frozen=True, slots=True)
class ForwardKinematicsResult:
    """Result of a hypothetical FK calculation."""

    robot_name: str

    body_name: str

    reference_body: str | None

    pose: Pose

    world_pose: Pose

    tool: Pose

    snapshot_time: float
