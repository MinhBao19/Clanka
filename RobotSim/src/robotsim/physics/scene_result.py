from dataclasses import dataclass

import numpy as np

from robotsim.scenes import Scene


@dataclass(frozen=True, slots=True)
class InitialSceneState:

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    activation: np.ndarray

    mocap_position: np.ndarray
    mocap_orientation: np.ndarray

    def __post_init__(self):

        for name in (
            "qpos",
            "qvel",
            "ctrl",
            "activation",
            "mocap_position",
            "mocap_orientation",
        ):

            value = np.array(
                getattr(self, name),
                dtype=np.float64,
                copy=True,
            )

            value.setflags(write=False)

            object.__setattr__(
                self,
                name,
                value,
            )


@dataclass(frozen=True, slots=True)
class SceneBuildResult:

    model: object

    scene: Scene

    initial_state: InitialSceneState
