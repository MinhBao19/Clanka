from dataclasses import dataclass
from math import isfinite

from robotsim.physics import (
    ActuatorCapability,
    ActuatorInfo,
    JointInfo,
    ModelMetadata,
    TransmissionType,
)

from robotsim.robots.exceptions import (
    AmbiguousActuatorError,
    UnsupportedControlError,
)


@dataclass(frozen=True, slots=True)
class PositionActuatorMapping:

    joint: JointInfo

    actuator: ActuatorInfo

    scale: float

    offset: float

    def to_control(
        self,
        position: float,
    ) -> float:

        return (
            self.scale * position
            + self.offset
        )

    def to_position(
        self,
        control: float,
    ) -> float:

        return (
            control - self.offset
        ) / self.scale


def create_position_mapping(
    joint: JointInfo,
    actuator: ActuatorInfo,
) -> PositionActuatorMapping | None:

    if not joint.is_scalar:
        return None

    if (
        actuator.transmission
        != TransmissionType.JOINT
    ):
        return None

    if actuator.joint_id != joint.id:
        return None

    if (
        actuator.capability
        != ActuatorCapability.POSITION
    ):
        return None

    gain = actuator.gain_parameters[0]

    bias_offset = actuator.bias_parameters[0]

    position_bias = actuator.bias_parameters[1]

    gear = actuator.gear[0]

    if not all(
        isfinite(value)
        for value in (
            gain,
            bias_offset,
            position_bias,
            gear,
        )
    ):
        return None

    if gain == 0.0 or gear == 0.0:
        return None

    scale = (
        -position_bias * gear / gain
    )

    offset = (
        -bias_offset / gain
    )

    if (
        scale == 0.0
        or not isfinite(scale)
        or not isfinite(offset)
    ):
        return None

    return PositionActuatorMapping(
        joint=joint,

        actuator=actuator,

        scale=scale,

        offset=offset,
    )


class ActuatorMapper:

    def __init__(
        self,
        metadata: ModelMetadata,
    ):

        self._metadata = metadata

        self._position_mappings = {}

        self._ambiguous_joints = set()

        for joint in metadata.joints:

            candidates = []

            for actuator in (
                metadata.get_joint_actuators(
                    joint.name
                )
            ):

                mapping = create_position_mapping(
                    joint,
                    actuator,
                )

                if mapping is not None:
                    candidates.append(mapping)

            if len(candidates) == 1:

                self._position_mappings[
                    joint.name
                ] = candidates[0]

            elif len(candidates) > 1:

                self._ambiguous_joints.add(
                    joint.name
                )

    @property
    def controllable_joint_names(
        self,
    ) -> tuple[str, ...]:

        return tuple(
            self._position_mappings
        )

    def get_position_mapping(
        self,
        joint_name: str,
    ) -> PositionActuatorMapping:

        self._metadata.get_joint(
            joint_name
        )

        if joint_name in self._ambiguous_joints:

            raise AmbiguousActuatorError(
                f"Joint '{joint_name}' has multiple "
                "position actuators"
            )

        if joint_name not in self._position_mappings:

            raise UnsupportedControlError(
                f"Joint '{joint_name}' does not "
                "support direct position control"
            )

        return self._position_mappings[
            joint_name
        ]