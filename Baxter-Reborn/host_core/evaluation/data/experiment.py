from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ReferenceSample:
    timestamp: float
    sequence_id: int
    limb: str

    shoulder: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray

    valid: bool = True
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CommandSample:
    timestamp: float
    sequence_id: int
    limb: str

    joint_names: tuple[str, ...]
    desired_joint_positions: np.ndarray
    sent_joint_positions: np.ndarray

    hold: bool = False
    valid: bool = True
    controller_input_sequence_id: int | None = None

    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RobotStateSample:
    timestamp: float
    sequence_id: int
    limb: str

    joint_names: tuple[str, ...]
    joint_positions: np.ndarray

    shoulder: np.ndarray | None = None
    elbow: np.ndarray | None = None
    wrist: np.ndarray | None = None

    valid: bool = True
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentMetadata:
    experiment_id: str
    controller_name: str
    robot: str
    environment: str
    controlled_limbs: tuple[str, ...]

    duration_seconds: float | None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Experiment:
    metadata: ExperimentMetadata

    references: tuple[ReferenceSample, ...]
    commands: tuple[CommandSample, ...]
    robot_states: tuple[RobotStateSample, ...]
    perception: tuple[dict, ...]