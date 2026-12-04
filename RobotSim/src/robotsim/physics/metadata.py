from dataclasses import dataclass
from enum import Enum


class JointType(str, Enum):
    REVOLUTE = "revolute"
    CONTINUOUS = "continuous"
    PRISMATIC = "prismatic"
    BALL = "ball"
    FLOATING = "floating"


class TransmissionType(str, Enum):
    JOINT = "joint"
    JOINT_IN_PARENT = "joint_in_parent"
    TENDON = "tendon"
    SITE = "site"
    BODY = "body"
    SLIDER_CRANK = "slider_crank"
    UNKNOWN = "unknown"

class ActuatorCapability(str, Enum):
    POSITION = "position"
    VELOCITY = "velocity"
    TORQUE = "torque"
    GENERAL = "general"

@dataclass(frozen=True, slots=True)
class JointInfo:

    id: int
    name: str
    type: JointType

    body_id: int
    body_name: str

    qpos_address: int
    qvel_address: int

    position_count: int
    dof_count: int

    axis: tuple[float, float, float]
    position: tuple[float, float, float]

    limited: bool
    position_range: tuple[float, float] | None

    default_position: tuple[float, ...]

    @property
    def is_scalar(self) -> bool:
        return (
            self.position_count == 1
            and self.dof_count == 1
        )


@dataclass(frozen=True, slots=True)
class ActuatorInfo:

    id: int
    name: str

    transmission: TransmissionType

    target_ids: tuple[int, ...]
    target_name: str | None

    joint_id: int | None
    joint_name: str | None

    control_limited: bool
    control_range: tuple[float, float] | None

    force_limited: bool
    force_range: tuple[float, float] | None

    gear: tuple[float, ...]

    gain_type: int
    bias_type: int
    dynamics_type: int

    gain_parameters: tuple[float, ...]
    bias_parameters: tuple[float, ...]
    dynamics_parameters: tuple[float, ...]
    capability: ActuatorCapability = ActuatorCapability.GENERAL


@dataclass(frozen=True, slots=True)
class BodyInfo:

    id: int
    name: str

    parent_id: int | None
    parent_name: str | None

    mass: float

    inertia: tuple[float, float, float]

    position: tuple[float, float, float]

    orientation: tuple[float, float, float, float]

    joint_ids: tuple[int, ...]
    geometry_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class KeyframeInfo:

    id: int
    name: str

    time: float

    qpos: tuple[float, ...]
    qvel: tuple[float, ...]
    control: tuple[float, ...]
    activation: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ModelMetadata:

    name: str

    joints: tuple[JointInfo, ...]
    actuators: tuple[ActuatorInfo, ...]
    bodies: tuple[BodyInfo, ...]
    keyframes: tuple[KeyframeInfo, ...]

    def get_joint(self, name: str) -> JointInfo:

        for joint in self.joints:
            if joint.name == name:
                return joint

        raise KeyError(f"Unknown joint: {name}")

    def get_actuator(self, name: str) -> ActuatorInfo:

        for actuator in self.actuators:
            if actuator.name == name:
                return actuator

        raise KeyError(f"Unknown actuator: {name}")

    def get_body(self, name: str) -> BodyInfo:

        for body in self.bodies:
            if body.name == name:
                return body

        raise KeyError(f"Unknown body: {name}")

    def get_keyframe(self, name: str) -> KeyframeInfo:

        for keyframe in self.keyframes:
            if keyframe.name == name:
                return keyframe

        raise KeyError(f"Unknown keyframe: {name}")

    def get_joint_actuators(
        self,
        joint_name: str,
    ) -> tuple[ActuatorInfo, ...]:

        joint = self.get_joint(joint_name)

        return tuple(
            actuator
            for actuator in self.actuators
            if actuator.joint_id == joint.id
        )
