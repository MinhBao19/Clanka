from dataclasses import dataclass
from collections.abc import Mapping
from types import MappingProxyType

from robotsim.physics import (
    ModelMetadata,
    PhysicsState,
)


JointValue = float | tuple[float, ...]


@dataclass(frozen=True, slots=True)
class JointState:

    name: str

    position: JointValue
    velocity: JointValue
    acceleration: JointValue


@dataclass(frozen=True, slots=True)
class ActuatorState:

    name: str

    control: float
    force: float


@dataclass(frozen=True, slots=True)
class BodyPose:

    name: str

    position: tuple[float, float, float]

    orientation: tuple[
        float,
        float,
        float,
        float,
    ]


@dataclass(frozen=True, slots=True)
class RobotState:

    time: float

    joints: Mapping[str, JointState]

    actuators: Mapping[str, ActuatorState]

    bodies: Mapping[str, BodyPose]

    contact_count: int


def extract_value(
    values,
    address: int,
    count: int,
) -> JointValue:

    if count == 1:
        return float(values[address])

    return tuple(
        float(value)
        for value in values[
            address:address + count
        ]
    )


def build_robot_state(
    metadata: ModelMetadata,
    state: PhysicsState,
) -> RobotState:

    joints = {}

    for joint in metadata.joints:

        joints[joint.name] = JointState(
            name=joint.name,

            position=extract_value(
                state.qpos,
                joint.qpos_address,
                joint.position_count,
            ),

            velocity=extract_value(
                state.qvel,
                joint.qvel_address,
                joint.dof_count,
            ),

            acceleration=extract_value(
                state.qacc,
                joint.qvel_address,
                joint.dof_count,
            ),
        )

    actuators = {}

    for actuator in metadata.actuators:

        actuators[actuator.name] = ActuatorState(
            name=actuator.name,

            control=float(
                state.ctrl[actuator.id]
            ),

            force=float(
                state.actuator_force[actuator.id]
            ),
        )

    bodies = {}

    for body in metadata.bodies:

        bodies[body.name] = BodyPose(
            name=body.name,

            position=tuple(
                float(value)
                for value in state.body_positions[
                    body.id
                ]
            ),

            orientation=tuple(
                float(value)
                for value in state.body_orientations[
                    body.id
                ]
            ),
        )

    return RobotState(
        time=state.time,

        joints=MappingProxyType(joints),

        actuators=MappingProxyType(actuators),

        bodies=MappingProxyType(bodies),

        contact_count=state.contact_count,
    )