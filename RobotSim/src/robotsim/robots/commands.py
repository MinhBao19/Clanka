from collections.abc import Mapping
from math import isfinite
from numbers import Real

import numpy as np

from robotsim.physics import (
    ActuatorInfo,
    JointInfo,
    ModelMetadata,
    PhysicsState,
)

from robotsim.robots.actuator_mapping import (
    ActuatorMapper,
)

from robotsim.robots.exceptions import (
    ActuatorLimitError,
    JointLimitError,
    RobotCommandError,
)


def validate_scalar(
    value,
    name: str,
) -> float:

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
    ):

        raise RobotCommandError(
            f"Command for '{name}' must be "
            "a real number"
        )

    value = float(value)

    if not isfinite(value):

        raise RobotCommandError(
            f"Command for '{name}' must be finite"
        )

    return value


def validate_joint_position(
    joint: JointInfo,
    value: float,
) -> float:

    value = validate_scalar(
        value,
        joint.name,
    )

    if joint.position_range is not None:

        lower, upper = joint.position_range

        if not lower <= value <= upper:

            raise JointLimitError(
                f"Joint '{joint.name}' target "
                f"{value:.6f} is outside "
                f"[{lower:.6f}, {upper:.6f}]"
            )

    return value


def validate_actuator_control(
    actuator: ActuatorInfo,
    value: float,
) -> float:

    value = validate_scalar(
        value,
        actuator.name,
    )

    if actuator.control_range is not None:

        lower, upper = actuator.control_range

        if not lower <= value <= upper:

            raise ActuatorLimitError(
                f"Actuator '{actuator.name}' control "
                f"{value:.6f} is outside "
                f"[{lower:.6f}, {upper:.6f}]"
            )

    return value


def build_actuator_command(
    metadata: ModelMetadata,
    state: PhysicsState,
    commands: Mapping[str, float],
) -> np.ndarray:

    control = state.ctrl.copy()

    for name, value in commands.items():

        actuator = metadata.get_actuator(
            name
        )

        control[actuator.id] = (
            validate_actuator_control(
                actuator,
                value,
            )
        )

    return control


def build_joint_position_command(
    mapper: ActuatorMapper,
    state: PhysicsState,
    commands: Mapping[str, float],
) -> np.ndarray:

    control = state.ctrl.copy()

    for name, value in commands.items():

        mapping = mapper.get_position_mapping(
            name
        )

        position = validate_joint_position(
            mapping.joint,
            value,
        )

        actuator_control = mapping.to_control(
            position
        )

        control[mapping.actuator.id] = (
            validate_actuator_control(
                mapping.actuator,
                actuator_control,
            )
        )

    return control