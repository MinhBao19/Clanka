from typing import Annotated, Literal

from pydantic import (
    Field,
    FiniteFloat,
    StringConstraints,
)

from robotsim.kinematics import Pose

from .schemas import APIRequest


# ---------------------------------------------------------
# Common types
# ---------------------------------------------------------

StrictFiniteFloat = Annotated[
    FiniteFloat,
    Field(strict=True),
]

FrameName = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=256,
        strict=True,
    ),
]

JointName = FrameName

Vector3 = tuple[
    StrictFiniteFloat,
    StrictFiniteFloat,
    StrictFiniteFloat,
]

Quaternion = tuple[
    StrictFiniteFloat,
    StrictFiniteFloat,
    StrictFiniteFloat,
    StrictFiniteFloat,
]

JointVector = Annotated[
    list[StrictFiniteFloat],
    Field(
        min_length=1,
        max_length=7,
    ),
]

JointValue = StrictFiniteFloat | JointVector

JointConfiguration = Annotated[
    dict[JointName, JointValue],
    Field(max_length=256),
]

ScalarJointConfiguration = Annotated[
    dict[JointName, StrictFiniteFloat],
    Field(max_length=256),
]

JointSelection = Annotated[
    list[JointName],
    Field(
        min_length=1,
        max_length=256,
    ),
]


# ---------------------------------------------------------
# Pose
# ---------------------------------------------------------

class PoseRequest(APIRequest):

    position: Vector3 = (
        0.0,
        0.0,
        0.0,
    )

    orientation: Quaternion = (
        0.0,
        0.0,
        0.0,
        1.0,
    )

    def to_pose(self) -> Pose:

        return Pose(
            position=self.position,
            orientation=self.orientation,
        )


# ---------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------

class ForwardKinematicsRequest(APIRequest):

    body: FrameName

    reference_body: FrameName | None = None

    joint_positions: JointConfiguration | None = None

    tool: PoseRequest | None = None

    enforce_limits: bool = Field(
        default=True,
        strict=True,
    )


class ForwardAllKinematicsRequest(APIRequest):

    reference_body: FrameName | None = None

    joint_positions: JointConfiguration | None = None

    enforce_limits: bool = Field(
        default=True,
        strict=True,
    )


# ---------------------------------------------------------
# Jacobian
# ---------------------------------------------------------

class JacobianRequest(ForwardKinematicsRequest):

    joint_names: JointSelection | None = None


# ---------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------

class IKOptionsRequest(APIRequest):

    mode: Literal[
        "position",
        "orientation",
        "pose",
    ] | None = None

    max_iterations: int | None = Field(
        default=None,
        ge=1,
        le=1000,
        strict=True,
    )

    damping: StrictFiniteFloat | None = Field(
        default=None,
        gt=0.0,
    )

    position_tolerance: StrictFiniteFloat | None = Field(
        default=None,
        gt=0.0,
    )

    orientation_tolerance: StrictFiniteFloat | None = Field(
        default=None,
        gt=0.0,
    )

    position_weight: StrictFiniteFloat | None = Field(
        default=None,
        gt=0.0,
    )

    orientation_weight: StrictFiniteFloat | None = Field(
        default=None,
        gt=0.0,
    )

    max_joint_step: StrictFiniteFloat | None = Field(
        default=None,
        gt=0.0,
    )

    minimum_step: StrictFiniteFloat | None = Field(
        default=None,
        gt=0.0,
    )

    max_backtracking_steps: int | None = Field(
        default=None,
        ge=1,
        le=32,
        strict=True,
    )


class InverseKinematicsRequest(APIRequest):

    body: FrameName

    target: PoseRequest

    reference_body: FrameName | None = None

    tool: PoseRequest | None = None

    joint_names: JointSelection | None = None

    initial_positions: ScalarJointConfiguration | None = None

    options: IKOptionsRequest | None = None
