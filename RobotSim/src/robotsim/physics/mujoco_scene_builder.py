from dataclasses import dataclass

import mujoco
import numpy as np

from robotsim.configuration.schema import (
    PhysicsConfig,
    SceneConfig,
    SceneRobotConfig,
    SceneObjectConfig,
)

from robotsim.entities import Entity, EntityType

from robotsim.scenes import Scene, SceneBuildError

from robotsim.physics.scene_result import (
    InitialSceneState,
    SceneBuildResult,
)


@dataclass(slots=True)
class AttachedRobot:

    config: SceneRobotConfig

    source_model: mujoco.MjModel


class MuJoCoSceneBuilder:

    GEOMETRY_TYPES = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    }

    JOINT_DIMENSIONS = {
        int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
        int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
        int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
        int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1),
    }

    def __init__(
        self,
        config: SceneConfig,
        physics_config: PhysicsConfig | None = None,
    ):

        self.config = config

        self.physics_config = (
            physics_config
            if physics_config is not None
            else PhysicsConfig()
        )

    def _configure_spec(self, spec):

        integrators = {
            "euler": mujoco.mjtIntegrator.mjINT_EULER,
            "rk4": mujoco.mjtIntegrator.mjINT_RK4,
            "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
            "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        }

        solvers = {
            "pgs": mujoco.mjtSolver.mjSOL_PGS,
            "cg": mujoco.mjtSolver.mjSOL_CG,
            "newton": mujoco.mjtSolver.mjSOL_NEWTON,
        }

        config = self.physics_config

        spec.option.integrator = integrators[
            config.integrator
        ]

        spec.option.solver = solvers[
            config.solver
        ]

        spec.option.gravity = config.gravity

        spec.option.iterations = config.solver_iterations

        spec.option.tolerance = config.solver_tolerance

    @staticmethod
    def _to_mujoco_quaternion(orientation):

        x, y, z, w = orientation

        return [w, x, y, z]

    @staticmethod
    def _lookup(model, object_type, name):

        index = mujoco.mj_name2id(
            model,
            object_type,
            name,
        )

        if index < 0:

            raise SceneBuildError(
                f"Compiled model is missing '{name}'"
            )

        return index

    def _add_environment(self, spec):

        config = self.config.environment

        entities = []

        if config.floor:

            spec.worldbody.add_geom(
                name="floor",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[
                    config.floor_size[0],
                    config.floor_size[1],
                    0.05,
                ],
                rgba=config.floor_color,
                friction=config.floor_friction,
            )

            entities.append(
                Entity(
                    name="floor",
                    type=EntityType.ENVIRONMENT,
                )
            )

        if config.lighting:

            spec.worldbody.add_light(
                name="overhead",
                pos=[0.0, 0.0, 3.0],
                dir=[0.0, 0.0, -1.0],
            )

            entities.append(
                Entity(
                    name="overhead",
                    type=EntityType.LIGHT,
                    position=(0.0, 0.0, 3.0),
                )
            )

        return entities

    def _attach_robot(
        self,
        spec,
        config: SceneRobotConfig,
    ):

        child = mujoco.MjSpec.from_file(
            str(config.model_path)
        )

        source_model = child.compile()

        self._validate_robot_source(
            source_model,
            config,
        )

        frame = spec.worldbody.add_frame(
            name=f"{config.name}_mount",
            pos=config.position,
            quat=self._to_mujoco_quaternion(
                config.orientation
            ),
        )

        spec.attach(
            child,
            prefix=f"{config.name}/",
            frame=frame,
        )

        return AttachedRobot(
            config=config,
            source_model=source_model,
        )

    def _validate_robot_source(self, model, config):

        roots = [
            index
            for index in range(1, model.nbody)
            if model.body_parentid[index] == 0
        ]

        if len(roots) != 1:

            raise SceneBuildError(
                f"Robot '{config.name}' must contain "
                "exactly one root body"
            )

        for index in range(model.njnt):

            if model.jnt_type[index] == (
                mujoco.mjtJoint.mjJNT_FREE
            ):

                raise SceneBuildError(
                    f"Robot '{config.name}' contains a floating "
                    "joint. Floating-base robot composition is "
                    "not supported yet."
                )

        if model.nmocap:

            raise SceneBuildError(
                f"Robot '{config.name}' contains mocap bodies, "
                "which are not supported in composed robots yet"
            )

        # Require named elements so that source-to-global
        # state mapping is unambiguous.

        for object_type, count, start in (
            (mujoco.mjtObj.mjOBJ_BODY, model.nbody, 1),
            (mujoco.mjtObj.mjOBJ_JOINT, model.njnt, 0),
            (mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu, 0),
        ):

            for index in range(start, count):

                name = mujoco.mj_id2name(
                    model,
                    object_type,
                    index,
                )

                if not name or "/" in name:

                    raise SceneBuildError(
                        f"Robot '{config.name}' contains an "
                        "unnamed or already namespaced element"
                    )

    def _geometry_size(self, config):

        if config.type == "box":

            return [
                value / 2.0
                for value in config.size
            ]

        if config.type == "sphere":

            return [
                config.size[0],
                0.0,
                0.0,
            ]

        return [
            config.size[0],
            config.size[1] / 2.0,
            0.0,
        ]

    def _add_object(
        self,
        spec,
        config: SceneObjectConfig,
    ):

        namespace = f"{config.name}/"

        body_name = namespace + "body"

        body = spec.worldbody.add_body(
            name=body_name,
            pos=config.position,
            quat=self._to_mujoco_quaternion(
                config.orientation
            ),
        )

        joint_names = ()

        if config.dynamic:

            joint_name = namespace + "free_joint"

            body.add_freejoint(
                name=joint_name
            )

            joint_names = (joint_name,)

        body.add_geom(
            name=namespace + "geometry",
            type=self.GEOMETRY_TYPES[config.type],
            size=self._geometry_size(config),
            mass=config.mass,
            rgba=config.color,
            friction=config.friction,
        )

        return Entity(
            name=config.name,
            type=EntityType.OBJECT,
            namespace=namespace,
            position=config.position,
            orientation=config.orientation,
            body_names=(body_name,),
            joint_names=joint_names,
            root_body_name=body_name,
        )

    def _create_robot_entity(
        self,
        model,
        attached: AttachedRobot,
    ):

        config = attached.config

        source = attached.source_model

        prefix = f"{config.name}/"

        def collect(object_type, count, start=0):

            names = []

            for index in range(start, count):

                local_name = mujoco.mj_id2name(
                    source,
                    object_type,
                    index,
                )

                global_name = prefix + local_name

                self._lookup(
                    model,
                    object_type,
                    global_name,
                )

                names.append(global_name)

            return tuple(names)

        bodies = collect(
            mujoco.mjtObj.mjOBJ_BODY,
            source.nbody,
            start=1,
        )

        joints = collect(
            mujoco.mjtObj.mjOBJ_JOINT,
            source.njnt,
        )

        actuators = collect(
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            source.nu,
        )

        root_id = next(
            index
            for index in range(1, source.nbody)
            if source.body_parentid[index] == 0
        )

        root_name = prefix + source.body(root_id).name

        return Entity(
            name=config.name,
            type=EntityType.ROBOT,
            namespace=prefix,
            position=config.position,
            orientation=config.orientation,
            body_names=bodies,
            joint_names=joints,
            actuator_names=actuators,
            root_body_name=root_name,
        )

    def _initialise_robot(
        self,
        model,
        data,
        attached: AttachedRobot,
    ):

        source = attached.source_model

        config = attached.config

        prefix = f"{config.name}/"

        source_data = mujoco.MjData(source)

        if config.initial_keyframe is None:

            mujoco.mj_resetData(
                source,
                source_data,
            )

        else:

            keyframe_id = self._lookup(
                source,
                mujoco.mjtObj.mjOBJ_KEY,
                config.initial_keyframe,
            )

            mujoco.mj_resetDataKeyframe(
                source,
                source_data,
                keyframe_id,
            )

        for source_id in range(source.njnt):

            local_name = source.joint(source_id).name

            target_id = self._lookup(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                prefix + local_name,
            )

            joint_type = int(
                source.jnt_type[source_id]
            )

            if int(model.jnt_type[target_id]) != joint_type:

                raise SceneBuildError(
                    f"Joint type mismatch: {prefix + local_name}"
                )

            nq, nv = self.JOINT_DIMENSIONS[joint_type]

            source_qpos = source.jnt_qposadr[source_id]
            target_qpos = model.jnt_qposadr[target_id]

            source_qvel = source.jnt_dofadr[source_id]
            target_qvel = model.jnt_dofadr[target_id]

            data.qpos[
                target_qpos:target_qpos + nq
            ] = source_data.qpos[
                source_qpos:source_qpos + nq
            ]

            data.qvel[
                target_qvel:target_qvel + nv
            ] = source_data.qvel[
                source_qvel:source_qvel + nv
            ]

        for source_id in range(source.nu):

            local_name = source.actuator(source_id).name

            target_id = self._lookup(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                prefix + local_name,
            )

            data.ctrl[target_id] = (
                source_data.ctrl[source_id]
            )

            source_count = int(
                source.actuator_actnum[source_id]
            )

            target_count = int(
                model.actuator_actnum[target_id]
            )

            if source_count != target_count:

                raise SceneBuildError(
                    f"Activation dimension mismatch: "
                    f"{prefix + local_name}"
                )

            if source_count > 0:

                source_address = int(
                    source.actuator_actadr[source_id]
                )

                target_address = int(
                    model.actuator_actadr[target_id]
                )

                data.act[
                    target_address:
                    target_address + target_count
                ] = source_data.act[
                    source_address:
                    source_address + source_count
                ]

    def _validate_initial_state(self, model, data):

        for array in (
            data.qpos,
            data.qvel,
            data.ctrl,
            data.act,
        ):

            if not np.all(np.isfinite(array)):

                raise SceneBuildError(
                    "Initial state contains non-finite values"
                )

        for index in range(model.njnt):

            if not model.jnt_limited[index]:
                continue

            joint_type = model.jnt_type[index]

            if joint_type not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                continue

            address = model.jnt_qposadr[index]

            value = data.qpos[address]

            lower, upper = model.jnt_range[index]

            if not lower - 1e-9 <= value <= upper + 1e-9:

                raise SceneBuildError(
                    f"Initial joint position outside limits: "
                    f"{model.joint(index).name} = {value}"
                )

        for index in range(model.nu):

            if not model.actuator_ctrllimited[index]:
                continue

            lower, upper = model.actuator_ctrlrange[index]

            value = data.ctrl[index]

            if not lower - 1e-9 <= value <= upper + 1e-9:

                raise SceneBuildError(
                    f"Initial actuator control outside limits: "
                    f"{model.actuator(index).name} = {value}"
                )

    def build(self) -> SceneBuildResult:

        try:

            return self._build()

        except SceneBuildError:

            raise

        except Exception as exc:

            raise SceneBuildError(
                f"Failed to build scene '{self.config.name}': {exc}"
            ) from exc

    def _build(self):

        spec = mujoco.MjSpec()

        spec.modelname = self.config.name

        self._configure_spec(spec)

        entities = self._add_environment(spec)

        attached_robots = []

        for config in self.config.robots:

            attached_robots.append(
                self._attach_robot(
                    spec,
                    config,
                )
            )

        for config in self.config.objects:

            entities.append(
                self._add_object(
                    spec,
                    config,
                )
            )

        model = spec.compile()

        data = mujoco.MjData(model)

        mujoco.mj_resetData(
            model,
            data,
        )

        for attached in attached_robots:

            entities.append(
                self._create_robot_entity(
                    model,
                    attached,
                )
            )

            self._initialise_robot(
                model,
                data,
                attached,
            )

        data.time = 0.0

        self._validate_initial_state(
            model,
            data,
        )

        initial_state = InitialSceneState(
            qpos=data.qpos,
            qvel=data.qvel,
            ctrl=data.ctrl,
            activation=data.act,
            mocap_position=data.mocap_pos,
            mocap_orientation=data.mocap_quat,
        )

        scene = Scene(
            name=self.config.name,
            entities=tuple(entities),
        )

        return SceneBuildResult(
            model=model,
            scene=scene,
            initial_state=initial_state,
        )

