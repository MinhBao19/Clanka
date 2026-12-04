from collections.abc import Sequence

import mujoco
import numpy as np

from robotsim.configuration.schema import RobotSimConfig
from robotsim.diagnostics import get_logger
from robotsim.physics.backend import PhysicsBackend
from robotsim.physics.state import ModelInfo, PhysicsState

from robotsim.physics.metadata import ModelMetadata

from robotsim.physics.mujoco_metadata import (
    extract_model_metadata,
)

from robotsim.entities import Entity, EntityType

from robotsim.scenes import Scene

from robotsim.physics.mujoco_scene_builder import (
    MuJoCoSceneBuilder,
)

from robotsim.rendering import (
    RenderingScene,
    create_rendering_scene,
)

from robotsim.kinematics.backend import (
    KinematicsContext,
)

from robotsim.kinematics.mujoco_backend import (
    MuJoCoKinematicsContext,
)

logger = get_logger(__name__)


class MuJoCoBackend(PhysicsBackend):

    INTEGRATORS = {
        "euler": mujoco.mjtIntegrator.mjINT_EULER,
        "rk4": mujoco.mjtIntegrator.mjINT_RK4,
        "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
        "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    }

    SOLVERS = {
        "pgs": mujoco.mjtSolver.mjSOL_PGS,
        "cg": mujoco.mjtSolver.mjSOL_CG,
        "newton": mujoco.mjtSolver.mjSOL_NEWTON,
    }

    def __init__(self, config: RobotSimConfig):

        self.config = config.model_copy(deep=True)

        self._closed = False

        self._rendering_scene: RenderingScene | None = None

        self._initial_scene_state = None

        if self.config.scene is not None:

            logger.info(
                "Building scene: %s",
                self.config.scene.name,
            )

            result = MuJoCoSceneBuilder(
                self.config.scene,
                self.config.physics,
            ).build()

            self.model = result.model

            self._scene = result.scene

            self._initial_scene_state = (
                result.initial_state
            )

            self._model_name = self.config.scene.name

        else:

            robot = self.config.robot

            model_path = robot.model_path

            logger.info(
                "Loading model: %s",
                model_path,
            )

            self.model = mujoco.MjModel.from_xml_path(
                str(model_path)
            )

            self._model_name = robot.name

        self._apply_configuration()

        self._metadata = extract_model_metadata(
            self.model,
            self._model_name,
        )

        if self.config.scene is None:

            self._scene = self._create_legacy_scene()

        self.data = mujoco.MjData(
            self.model
        )

        self.reset()

        logger.info(
            "MuJoCo backend initialised: %s",
            self._model_name,
        )

        logger.info(
            "Bodies=%d | Joints=%d | DOF=%d | Actuators=%d",
            self.model.nbody,
            self.model.njnt,
            self.model.nv,
            self.model.nu,
        )

    def _create_legacy_scene(self) -> Scene:

        metadata = self._metadata

        bodies = tuple(
            body.name
            for body in metadata.bodies
            if body.id != 0
        )

        roots = tuple(
            body.name
            for body in metadata.bodies
            if body.parent_id == 0
        )

        entity = Entity(
            name=self.config.robot.name,
            type=EntityType.ROBOT,
            namespace="",
            body_names=bodies,
            joint_names=tuple(
                joint.name
                for joint in metadata.joints
            ),
            actuator_names=tuple(
                actuator.name
                for actuator in metadata.actuators
            ),
            root_body_name=(
                roots[0]
                if len(roots) == 1
                else None
            ),
        )

        return Scene(
            name=self._model_name,
            entities=(entity,),
        )

    def get_scene(self) -> Scene:

        self._ensure_open()

        return self._scene

    def _ensure_open(self) -> None:

        if self._closed:
            raise RuntimeError("Physics backend is closed")

    def _apply_configuration(self) -> None:

        simulation = self.config.simulation
        physics = self.config.physics

        self.model.opt.timestep = simulation.timestep

        self.model.opt.gravity[:] = physics.gravity

        self.model.opt.integrator = self.INTEGRATORS[
            physics.integrator
        ]

        self.model.opt.solver = self.SOLVERS[
            physics.solver
        ]

        self.model.opt.iterations = (
            physics.solver_iterations
        )

        self.model.opt.tolerance = (
            physics.solver_tolerance
        )

    @property
    def timestep(self) -> float:

        self._ensure_open()

        return float(self.model.opt.timestep)

    @property
    def time(self) -> float:

        self._ensure_open()

        return float(self.data.time)

    def step(self, steps: int = 1) -> None:

        self._ensure_open()

        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or steps < 1
        ):
            raise ValueError(
                "steps must be a positive integer"
            )

        mujoco.mj_step(
            self.model,
            self.data,
            nstep=steps,
        )

    def reset(self) -> None:

        self._ensure_open()

        if self._initial_scene_state is not None:

            mujoco.mj_resetData(
                self.model,
                self.data,
            )

            initial = self._initial_scene_state

            self.data.qpos[:] = initial.qpos

            self.data.qvel[:] = initial.qvel

            self.data.ctrl[:] = initial.ctrl

            self.data.act[:] = initial.activation

            self.data.mocap_pos[:] = (
                initial.mocap_position
            )

            self.data.mocap_quat[:] = (
                initial.mocap_orientation
            )

            reset_source = "combined_scene"

        else:

            keyframe_name = (
                self.config.robot.initial_keyframe
            )

            if keyframe_name is None:

                mujoco.mj_resetData(
                    self.model,
                    self.data,
                )

            else:

                keyframe_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_KEY,
                    keyframe_name,
                )

                if keyframe_id < 0:

                    raise ValueError(
                        f"Unknown initial keyframe "
                        f"'{keyframe_name}' for robot "
                        f"'{self.config.robot.name}'"
                    )

                mujoco.mj_resetDataKeyframe(
                    self.model,
                    self.data,
                    keyframe_id,
                )

            reset_source = keyframe_name

        self.data.time = 0.0

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        logger.debug(
            "Physics state reset | source=%s",
            reset_source,
        )

    def forward(self) -> None:

        self._ensure_open()

        mujoco.mj_forward(
            self.model,
            self.data,
        )

    def get_state(self) -> PhysicsState:

        self._ensure_open()

        # Synchronise derived quantities with current qpos/qvel.
        self.forward()

        return PhysicsState(
            time=float(self.data.time),

            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            qacc=self.data.qacc.copy(),

            ctrl=self.data.ctrl.copy(),

            actuator_force=(
                self.data.actuator_force.copy()
            ),

            body_positions=self.data.xpos.copy(),

            body_orientations=(
                self.data.xquat[:, [1, 2, 3, 0]].copy()
            ),

            contact_count=int(self.data.ncon),
        )

    def _get_names(
        self,
        object_type: mujoco.mjtObj,
        count: int,
        prefix: str,
    ) -> tuple[str, ...]:

        names = []

        for index in range(count):

            name = mujoco.mj_id2name(
                self.model,
                object_type,
                index,
            )

            names.append(
                name if name is not None
                else f"{prefix}_{index}"
            )

        return tuple(names)
    
    def get_model_metadata(self) -> ModelMetadata:

        self._ensure_open()

        return self._metadata

    def get_model_info(self) -> ModelInfo:

        self._ensure_open()

        return ModelInfo(
            name=self._model_name,

            timestep=self.timestep,

            body_count=self.model.nbody,
            joint_count=self.model.njnt,
            position_count=self.model.nq,
            dof_count=self.model.nv,
            actuator_count=self.model.nu,
            geometry_count=self.model.ngeom,
            sensor_count=self.model.nsensor,

            body_names=self._get_names(
                mujoco.mjtObj.mjOBJ_BODY,
                self.model.nbody,
                "body",
            ),

            joint_names=self._get_names(
                mujoco.mjtObj.mjOBJ_JOINT,
                self.model.njnt,
                "joint",
            ),

            actuator_names=self._get_names(
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                self.model.nu,
                "actuator",
            ),
        )

    def set_control(
        self,
        control: Sequence[float],
    ) -> None:

        self._ensure_open()

        values = np.asarray(
            control,
            dtype=np.float64,
        )

        expected_shape = (self.model.nu,)

        if values.shape != expected_shape:
            raise ValueError(
                f"Expected control shape {expected_shape}, "
                f"received {values.shape}"
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Control contains non-finite values"
            )

        values = values.copy()

        limited = (
            self.model.actuator_ctrllimited.astype(bool)
        )

        values[limited] = np.clip(
            values[limited],
            self.model.actuator_ctrlrange[limited, 0],
            self.model.actuator_ctrlrange[limited, 1],
        )

        self.data.ctrl[:] = values

    def close(self) -> None:

        if self._closed:
            return

        self._closed = True

        self.data = None
        self.model = None

        logger.info("MuJoCo backend closed")

    def get_rendering_scene(self) -> RenderingScene:

        self._ensure_open()

        if self._rendering_scene is None:

            self._rendering_scene = (
                create_rendering_scene(
                    self.model,
                    self._model_name,
                )
            )

        return self._rendering_scene

    def create_kinematics_context(
        self,
        metadata: ModelMetadata,
    ) -> KinematicsContext:

        self._ensure_open()

        return MuJoCoKinematicsContext(
            model=self.model,
            source_data=self.data,
            metadata=metadata,
        )
