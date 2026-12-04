from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PhysicsState:
    time: float

    qpos: FloatArray
    qvel: FloatArray
    qacc: FloatArray

    ctrl: FloatArray
    actuator_force: FloatArray

    body_positions: FloatArray
    body_orientations: FloatArray

    contact_count: int


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str

    timestep: float

    body_count: int
    joint_count: int
    position_count: int
    dof_count: int
    actuator_count: int
    geometry_count: int
    sensor_count: int

    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
