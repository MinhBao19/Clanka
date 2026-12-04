from collections.abc import Mapping, Sequence

from numbers import Real
from threading import RLock

import mujoco
import numpy as np

from robotsim.physics.metadata import (
    JointInfo,
    JointType,
    ModelMetadata,
)

from robotsim.kinematics.backend import (
    KinematicsContext,
)

from robotsim.kinematics.types import (
    Pose,
    JointValue,
    ForwardKinematicsResult,
    validate_vector,
)

from robotsim.kinematics.transforms import (
    compose_poses,
    relative_pose,
)

from robotsim.kinematics.exceptions import (
    InvalidConfigurationError,
    UnknownFrameError,
    KinematicsValidationError,
)

from scipy.spatial.transform import Rotation

from robotsim.kinematics.jacobian import (
    JacobianColumn,
    JacobianResult,
)


class MuJoCoKinematicsContext(KinematicsContext):

    def __init__(
        self,
        model: mujoco.MjModel,
        source_data: mujoco.MjData,
        metadata: ModelMetadata,
    ):

        self._model = model

        self._metadata = metadata

        self._lock = RLock()

        # Independent MuJoCo computation data.
        self._data = mujoco.MjData(model)

        # Immutable reference configuration for
        # subsequent hypothetical evaluations.
        self._reference_qpos = source_data.qpos.copy()

        self._reference_mocap_pos = (
            source_data.mocap_pos.copy()
        )

        self._reference_mocap_quat = (
            source_data.mocap_quat.copy()
        )

        self._snapshot_time = float(
            source_data.time
        )

        self._joints = {
            joint.name: joint
            for joint in metadata.joints
        }

        self._bodies = {
            body.name: body
            for body in metadata.bodies
        }

        self._reference_qpos.setflags(
            write=False
        )

        self._reference_mocap_pos.setflags(
            write=False
        )

        self._reference_mocap_quat.setflags(
            write=False
        )

        self._prepare_configuration(
            joint_positions=None,
            enforce_limits=True,
        )

    @property
    def robot_name(self) -> str:

        return self._metadata.name

    @property
    def snapshot_time(self) -> float:

        return self._snapshot_time

    @property
    def body_names(self) -> tuple[str, ...]:

        return tuple(self._bodies)

    @property
    def joint_names(self) -> tuple[str, ...]:

        return tuple(self._joints)

    def get_joint_positions(
        self,
    ) -> dict[str, float | tuple[float, ...]]:

        result = {}

        for name, joint in self._joints.items():

            start = joint.qpos_address

            end = start + joint.position_count

            values = self._reference_qpos[
                start:end
            ]

            if joint.is_scalar:

                result[name] = float(values[0])

            else:

                result[name] = tuple(
                    float(value)
                    for value in values
                )

        return result

    def _get_body_id(
        self,
        name: str,
    ) -> int:

        if name not in self._bodies:

            raise UnknownFrameError(
                f"Unknown body '{name}' "
                f"for robot '{self.robot_name}'"
            )

        return self._bodies[name].id

    def _validate_scalar(
        self,
        joint: JointInfo,
        value,
        enforce_limits: bool,
    ) -> float:

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
        ):

            raise InvalidConfigurationError(
                f"Joint '{joint.name}' "
                "requires a scalar real value"
            )

        value = float(value)

        if not np.isfinite(value):

            raise InvalidConfigurationError(
                f"Joint '{joint.name}' "
                "contains a non-finite value"
            )

        if (
            enforce_limits
            and joint.limited
            and joint.position_range is not None
        ):

            minimum, maximum = (
                joint.position_range
            )

            if not minimum <= value <= maximum:

                raise InvalidConfigurationError(
                    f"Joint '{joint.name}' "
                    f"value {value} is outside "
                    f"[{minimum}, {maximum}]"
                )

        return value

    @staticmethod
    def _normalise_quaternion(
        quaternion: np.ndarray,
        joint_name: str,
    ) -> np.ndarray:

        norm = np.linalg.norm(quaternion)

        if not np.isfinite(norm) or norm < 1e-12:

            raise InvalidConfigurationError(
                f"Joint '{joint_name}' "
                "has an invalid quaternion"
            )

        return quaternion / norm

    def _validate_joint_value(
        self,
        joint: JointInfo,
        value: JointValue,
        enforce_limits: bool,
    ) -> np.ndarray:

        if joint.is_scalar:

            scalar = self._validate_scalar(
                joint,
                value,
                enforce_limits,
            )

            return np.asarray(
                [scalar],
                dtype=np.float64,
            )

        try:

            values = validate_vector(
                value,
                joint.position_count,
                f"Joint '{joint.name}'",
            )

        except KinematicsValidationError as exc:

            raise InvalidConfigurationError(
                str(exc)
            ) from exc

        values = np.asarray(
            values,
            dtype=np.float64,
        )

        # Multi-DOF joint configurations preserve
        # the native MuJoCo qpos convention.
        #
        # Ball joint:
        #   [qw, qx, qy, qz]
        #
        # Floating joint:
        #   [x, y, z, qw, qx, qy, qz]

        if joint.type == JointType.BALL:

            values[:] = self._normalise_quaternion(
                values,
                joint.name,
            )

            if (
                enforce_limits
                and joint.limited
                and joint.position_range is not None
            ):

                maximum_angle = (
                    joint.position_range[1]
                )

                angle = 2.0 * np.arccos(
                    np.clip(
                        abs(values[0]),
                        0.0,
                        1.0,
                    )
                )

                if angle > maximum_angle + 1e-9:

                    raise InvalidConfigurationError(
                        f"Ball joint '{joint.name}' "
                        "exceeds its angular limit"
                    )

        elif joint.type == JointType.FLOATING:

            values[3:7] = (
                self._normalise_quaternion(
                    values[3:7],
                    joint.name,
                )
            )

        else:

            raise InvalidConfigurationError(
                f"Unsupported multi-DOF joint "
                f"'{joint.name}'"
            )

        return values

    def _prepare_configuration(
        self,
        joint_positions: Mapping[str, JointValue] | None,
        enforce_limits: bool,
    ) -> None:

        # Start every evaluation from the same
        # captured configuration.
        qpos = self._reference_qpos.copy()

        if joint_positions is not None:

            if not isinstance(
                joint_positions,
                Mapping,
            ):

                raise InvalidConfigurationError(
                    "Joint positions must be a mapping"
                )

            for name, value in joint_positions.items():

                if name not in self._joints:

                    raise InvalidConfigurationError(
                        f"Unknown joint '{name}' "
                        f"for robot '{self.robot_name}'"
                    )

                joint = self._joints[name]

                values = self._validate_joint_value(
                    joint,
                    value,
                    enforce_limits,
                )

                start = joint.qpos_address

                end = (
                    start + joint.position_count
                )

                qpos[start:end] = values

        self._data.qpos[:] = qpos

        self._data.mocap_pos[:] = (
            self._reference_mocap_pos
        )

        self._data.mocap_quat[:] = (
            self._reference_mocap_quat
        )

        self._data.time = self._snapshot_time

        # Calculate body and geometry transformations
        # without running the full dynamics pipeline.
        mujoco.mj_kinematics(
            self._model,
            self._data,
        )

        # Prepare centre-of-mass quantities and
        # motion axes required by future Jacobians.
        mujoco.mj_comPos(
            self._model,
            self._data,
        )

    def _get_world_pose(
        self,
        body_id: int,
    ) -> Pose:

        position = self._data.xpos[
            body_id
        ]

        quaternion = self._data.xquat[
            body_id
        ]

        # MuJoCo WXYZ -> RobotSim XYZW.
        orientation = quaternion[
            [1, 2, 3, 0]
        ]

        return Pose(
            position=tuple(position),
            orientation=tuple(orientation),
        )

    def forward(
        self,
        body: str,
        joint_positions: Mapping[str, JointValue] | None = None,
        *,
        reference_body: str | None = None,
        tool: Pose | None = None,
        enforce_limits: bool = True,
    ) -> ForwardKinematicsResult:

        body_id = self._get_body_id(body)

        reference_id = (
            self._get_body_id(reference_body)
            if reference_body is not None
            else None
        )

        if tool is None:

            tool = Pose.identity()

        elif not isinstance(tool, Pose):

            raise KinematicsValidationError(
                "Tool offset must be a Pose"
            )

        with self._lock:

            self._prepare_configuration(
                joint_positions,
                enforce_limits,
            )

            body_pose = self._get_world_pose(
                body_id
            )

            world_pose = compose_poses(
                body_pose,
                tool,
            )

            if reference_id is None:

                pose = world_pose

            else:

                reference_pose = (
                    self._get_world_pose(
                        reference_id
                    )
                )

                pose = relative_pose(
                    reference_pose,
                    world_pose,
                )

            return ForwardKinematicsResult(
                robot_name=self.robot_name,
                body_name=body,
                reference_body=reference_body,
                pose=pose,
                world_pose=world_pose,
                tool=tool,
                snapshot_time=self.snapshot_time,
            )

    def forward_all(
        self,
        joint_positions: Mapping[str, JointValue] | None = None,
        *,
        reference_body: str | None = None,
        enforce_limits: bool = True,
    ) -> dict[str, Pose]:

        reference_id = (
            self._get_body_id(reference_body)
            if reference_body is not None
            else None
        )

        with self._lock:

            self._prepare_configuration(
                joint_positions,
                enforce_limits,
            )

            reference_pose = (
                self._get_world_pose(reference_id)
                if reference_id is not None
                else None
            )

            result = {}

            for name, body in self._bodies.items():

                world_pose = self._get_world_pose(
                    body.id
                )

                result[name] = (
                    relative_pose(
                        reference_pose,
                        world_pose,
                    )
                    if reference_pose is not None
                    else world_pose
                )

            return result

    def _resolve_jacobian_columns(
        self,
        joint_names: Sequence[str] | None,
    ) -> tuple[JacobianColumn, ...]:

        if joint_names is None:

            names = self.joint_names

        else:

            if isinstance(
                joint_names,
                (str, bytes),
            ):

                raise InvalidConfigurationError(
                    "joint_names must be a "
                    "sequence of joint names"
                )

            names = tuple(joint_names)

        if not names:

            raise InvalidConfigurationError(
                "At least one joint must "
                "be selected"
            )

        if any(
            not isinstance(name, str)
            for name in names
        ):

            raise InvalidConfigurationError(
                "Joint names must be strings"
            )

        if len(set(names)) != len(names):

            raise InvalidConfigurationError(
                "Duplicate joint names are "
                "not permitted"
            )

        columns = []

        for name in names:

            if name not in self._joints:

                raise InvalidConfigurationError(
                    f"Unknown joint '{name}' "
                    f"for robot '{self.robot_name}'"
                )

            joint = self._joints[name]

            for index in range(
                joint.dof_count
            ):

                columns.append(
                    JacobianColumn(
                        joint_name=name,
                        local_dof_index=index,
                        global_dof_index=(
                            joint.qvel_address
                            + index
                        ),
                    )
                )

        return tuple(columns)

    def _world_jacobian(
        self,
        body_id: int,
        world_point,
    ) -> tuple[np.ndarray, np.ndarray]:

        linear = np.zeros(
            (3, self._model.nv),
            dtype=np.float64,
        )

        angular = np.zeros(
            (3, self._model.nv),
            dtype=np.float64,
        )

        point = np.asarray(
            world_point,
            dtype=np.float64,
        )

        mujoco.mj_jac(
            self._model,
            self._data,
            linear,
            angular,
            point,
            body_id,
        )

        return linear, angular

    @staticmethod
    def _skew(
        vector,
    ) -> np.ndarray:

        x, y, z = vector

        return np.array([
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ], dtype=np.float64)

    def jacobian(
        self,
        body: str,
        joint_positions: Mapping[str, JointValue] | None = None,
        *,
        joint_names: Sequence[str] | None = None,
        reference_body: str | None = None,
        tool: Pose | None = None,
        enforce_limits: bool = True,
    ) -> JacobianResult:

        body_id = self._get_body_id(body)

        reference_id = (
            self._get_body_id(reference_body)
            if reference_body is not None
            else None
        )

        if tool is None:

            tool = Pose.identity()

        elif not isinstance(tool, Pose):

            raise KinematicsValidationError(
                "Tool offset must be a Pose"
            )

        columns = (
            self._resolve_jacobian_columns(
                joint_names
            )
        )

        indices = np.asarray(
            [
                column.global_dof_index
                for column in columns
            ],
            dtype=np.int64,
        )

        with self._lock:

            self._prepare_configuration(
                joint_positions,
                enforce_limits,
            )

            body_pose = self._get_world_pose(
                body_id
            )

            world_pose = compose_poses(
                body_pose,
                tool,
            )

            linear, angular = (
                self._world_jacobian(
                    body_id,
                    world_pose.position,
                )
            )

            if reference_id is None:

                pose = world_pose

            else:

                reference_pose = (
                    self._get_world_pose(
                        reference_id
                    )
                )

                reference_linear, reference_angular = (
                    self._world_jacobian(
                        reference_id,
                        reference_pose.position,
                    )
                )

                displacement = (
                    np.asarray(
                        world_pose.position
                    )
                    - np.asarray(
                        reference_pose.position
                    )
                )

                world_to_reference = (
                    Rotation.from_quat(
                        reference_pose.orientation
                    )
                    .inv()
                    .as_matrix()
                )

                # Relative linear velocity includes
                # motion of the reference origin
                # and rotation of its coordinate axes.
                linear = (
                    world_to_reference
                    @ (
                        linear
                        - reference_linear
                        + self._skew(displacement)
                        @ reference_angular
                    )
                )

                # Relative angular velocity.
                angular = (
                    world_to_reference
                    @ (
                        angular
                        - reference_angular
                    )
                )

                pose = relative_pose(
                    reference_pose,
                    world_pose,
                )

            # Select only the requested robot DOFs.
            #
            # MuJoCo initially calculates the
            # Jacobian for the complete scene.
            linear = linear[:, indices]

            angular = angular[:, indices]

            return JacobianResult(
                robot_name=self.robot_name,
                body_name=body,
                reference_body=reference_body,
                tool=tool,
                pose=pose,
                columns=columns,
                linear=linear,
                angular=angular,
                snapshot_time=self.snapshot_time,
            )

    def get_joint_info(
        self,
        name: str,
    ) -> JointInfo:

        if name not in self._joints:

            raise InvalidConfigurationError(
                f"Unknown joint '{name}' "
                f"for robot '{self.robot_name}'"
            )

        return self._joints[name]
