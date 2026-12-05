"""Constrained kinematics using the same Baxter model as RobotSim."""

from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MODEL_DIR = Path(__file__).resolve().parents[1] / "RobotSim" / "assets" / "robots" / "baxter"
MJCF = MODEL_DIR / "baxter.xml"
URDF = MODEL_DIR / "source" / "baxter_description" / "urdf" / "baxter_base" / "baxter_base.urdf.xacro"
SIDES = ("left", "right")
JOINT_SUFFIXES = ("s0", "s1", "e0", "e1", "w0", "w1", "w2")
FINGER_SUFFIXES = ("l_finger_joint", "r_finger_joint")
ROTATION_WEIGHT = 0.2
SEED_WEIGHT = 0.0002
# The cylindrical proxies of these neighboring links overlap around their joints.
_NEIGHBOR_PROXIES = {
    frozenset(f"{side}_{name}" for name in pair)
    for side in SIDES
    for pair in (("upper_shoulder", "upper_elbow"), ("upper_elbow_visual", "upper_forearm"),
                 ("upper_forearm_visual", "wrist"))
}


class MotionIKError(ValueError):
    """A requested tool pose has no acceptable solution with the supplied locks."""


def _pose_matrix(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.reshape(3, 3)
    matrix[:3, 3] = position
    return matrix


def _pose(value) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8)):
        raise MotionIKError("IK target must be a finite 4×4 transform")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0:
        raise MotionIKError("IK target rotation must be a proper rotation matrix")
    return matrix


def _inverse_left_jacobian(vector: np.ndarray) -> np.ndarray:
    """Derivative of the SO(3) log for a small, left-applied rotation."""
    x, y, z = vector
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    angle = np.linalg.norm(vector)
    coefficient = (1 - 0.5 * angle / np.tan(0.5 * angle)) / angle**2 if angle > 1e-4 else 1 / 12
    return np.eye(3) - 0.5 * skew + coefficient * (skew @ skew)


class BaxterKinematics:
    """Forward and inverse kinematics in Baxter base coordinates.

    The state is local to this solver. There are no actuator commands or
    network operations. A keyframe-locked joint is removed from the solve.
    """

    def __init__(
        self,
        arm: str = "left",
        *,
        position_tolerance_m: float = 0.004,
        rotation_tolerance_rad: float = 0.06,
    ):
        if arm not in SIDES:
            raise ValueError("arm must be left or right")
        if not all(np.isfinite(value) and value > 0 for value in (
            position_tolerance_m, rotation_tolerance_rad,
        )):
            raise ValueError("IK tolerances must be positive and finite")
        self.arm = arm
        self.position_tolerance_m = position_tolerance_m
        self.rotation_tolerance_rad = rotation_tolerance_rad
        self.joint_names_by_arm = {
            side: tuple(f"{side}_{joint}" for joint in JOINT_SUFFIXES)
            for side in SIDES
        }
        self.joint_names = self.joint_names_by_arm[arm]

        self._model = mujoco.MjModel.from_xml_path(str(MJCF))
        self._data = mujoco.MjData(self._model)
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._model.key("home").id)
        self._home_qpos = self._data.qpos.copy()
        self._joint_ids = {
            side: np.array([self._model.joint(name).id for name in names])
            for side, names in self.joint_names_by_arm.items()
        }
        self._qpos = {
            side: self._model.jnt_qposadr[ids].copy() for side, ids in self._joint_ids.items()
        }
        self._dofs = self._model.jnt_dofadr[self._joint_ids[arm]].copy()
        self._ranges = {
            side: self._model.jnt_range[ids].copy() for side, ids in self._joint_ids.items()
        }
        self._finger_joints = {
            side: [self._model.joint(f"{side}_gripper_{suffix}") for suffix in FINGER_SUFFIXES]
            for side in SIDES
        }
        self._body_names = tuple(self._model.body(i).name for i in range(1, self._model.nbody))
        self._tcp_id = self._model.body(f"{arm}_gripper_tcp").id
        self._jp = np.zeros((3, self._model.nv))
        self._jr = np.zeros((3, self._model.nv))
        self.limits = self._ranges[arm].copy()
        self.start_positions = {side: self._home_qpos[indices].copy() for side, indices in self._qpos.items()}

        description = ElementTree.parse(URDF).getroot()
        limits_by_name = {
            joint.get("name"): float(limit.get("velocity"))
            for joint in description.findall("joint")
            if (limit := joint.find("limit")) is not None and limit.get("velocity") is not None
        }
        self.velocity_limits = np.array([limits_by_name[name] for name in self.joint_names])

    @property
    def mj_model(self) -> mujoco.MjModel:
        """Baxter model shared with the trajectory visualizer."""
        return self._model

    def _configuration(self, positions, arm: str) -> np.ndarray:
        values = np.asarray(positions, dtype=float)
        limits = self._ranges[arm]
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError(f"{arm} arm requires seven finite joint angles")
        if np.any(values < limits[:, 0]) or np.any(values > limits[:, 1]):
            raise ValueError(f"{arm} arm configuration exceeds Baxter joint limits")
        return values

    def _update_arm(self, positions: np.ndarray) -> None:
        self._data.qpos[self._qpos[self.arm]] = positions
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)

    def forward(self, positions, *, arm=None) -> np.ndarray:
        """Return base-from-TCP for seven angles in radians, defaulting to the active arm."""
        arm = self.arm if arm is None else arm
        self._data.qpos[:] = self._home_qpos
        self._data.qpos[self._qpos[arm]] = self._configuration(positions, arm)
        mujoco.mj_kinematics(self._model, self._data)
        tcp = self._data.body(f"{arm}_gripper_tcp")
        return _pose_matrix(tcp.xmat, tcp.xpos)

    def _set_configuration(self, left_q, right_q, grippers):
        self._data.qpos[:] = self._home_qpos
        self._data.qpos[self._qpos["left"]] = self._configuration(left_q, "left")
        self._data.qpos[self._qpos["right"]] = self._configuration(right_q, "right")
        for side, opening in (grippers or {}).items():
            if side not in self._finger_joints or not isinstance(opening, Real) or not 0 <= opening <= 1:
                raise ValueError("gripper openings must be in [0, 1] for named Baxter arms")
            for joint in self._finger_joints[side]:
                low, high = joint.range
                extension = high if abs(high) > abs(low) else low
                self._data.qpos[joint.qposadr[0]] = extension * opening

    def self_contact(self, left_q, right_q, grippers):
        """Return the first penetrating pair in the model's robot geometry."""
        self._set_configuration(left_q, right_q, grippers)
        mujoco.mj_fwdPosition(self._model, self._data)
        for contact in self._data.contact:
            if contact.dist < -1e-4:
                pair = (contact.geom1, contact.geom2)
                bodies = frozenset(self._model.body(self._model.geom_bodyid[geom]).name for geom in pair)
                if bodies not in _NEIGHBOR_PROXIES:
                    return tuple(self._model.geom(geom).name for geom in pair)
        return None

    def links(self, left_q, right_q, grippers: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
        """Evaluate body transforms for both arms and normalized gripper openings."""
        self._set_configuration(left_q, right_q, grippers)
        mujoco.mj_kinematics(self._model, self._data)
        return {
            name: _pose_matrix(self._data.body(name).xmat, self._data.body(name).xpos)
            for name in self._body_names
        }

    def solve(self, target, seed, locked: Mapping[str, float] | None = None, *, accept=None) -> np.ndarray:
        """Find a bounded configuration and hold all supplied joints exactly."""
        target = _pose(target)
        seed = self._configuration(seed, self.arm)
        fixed = seed.copy()
        free = np.ones(len(seed), dtype=bool)
        for name, value in (locked or {}).items():
            full_name = f"{self.arm}_{name}" if name in JOINT_SUFFIXES else name
            if full_name not in self.joint_names:
                raise MotionIKError(f"Unknown {self.arm} arm keyframe joint {name!r}")
            index = self.joint_names.index(full_name)
            low, high = self.limits[index]
            if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
                raise MotionIKError(f"Keyframe joint {full_name} is outside [{low:g}, {high:g}] rad")
            if not free[index] and fixed[index] != value:
                raise MotionIKError(f"Conflicting keyframe values for {full_name}")
            free[index] = False
            fixed[index] = value

        self._data.qpos[:] = self._home_qpos
        target_position = target[:3, 3]
        target_rotation = target[:3, :3]
        seed_free = seed[free]
        dofs = self._dofs[free]

        def evaluate(values):
            fixed[free] = values
            self._update_arm(fixed)
            position_error = self._data.xpos[self._tcp_id] - target_position
            rotation = self._data.xmat[self._tcp_id].reshape(3, 3)
            rotation_error = Rotation.from_matrix(rotation @ target_rotation.T).as_rotvec()
            return position_error, rotation_error

        def residual(values):
            position, rotation = evaluate(values)
            return np.concatenate((position, ROTATION_WEIGHT * rotation, SEED_WEIGHT * (values - seed_free)))

        def jacobian(values):
            _, rotation = evaluate(values)
            mujoco.mj_jacBody(self._model, self._data, self._jp, self._jr, self._tcp_id)
            angular = _inverse_left_jacobian(rotation) @ self._jr[:, dofs]
            return np.vstack((self._jp[:, dofs], ROTATION_WEIGHT * angular, SEED_WEIGHT * np.eye(len(values))))

        starts = [seed_free]
        if free.any():
            starts.append(self.start_positions[self.arm][free])
            neutral = self.start_positions[self.arm].copy()
            neutral[0] = -0.55 if self.arm == "left" else 0.55
            neutral[3] = 1.8
            starts.append(neutral[free])
        bounds = self.limits[free].T
        if accept is not None and free.any():
            for elbow in (-1.6, -0.8, 0., 0.8, 1.6):
                alternative = neutral.copy()
                alternative[2] = elbow
                starts.append(np.clip(alternative[free], *bounds))
        closest = (float("inf"), float("inf"))
        rejected = False
        for values in starts:
            if free.any():
                result = least_squares(
                    residual, values, jac=jacobian, bounds=bounds, max_nfev=150,
                    ftol=1e-8, xtol=1e-8, gtol=1e-8,
                )
                values = result.x
            position, rotation = (np.linalg.norm(error) for error in evaluate(values))
            if position <= self.position_tolerance_m and rotation <= self.rotation_tolerance_rad:
                if accept is None or accept(fixed):
                    return fixed.copy()
                rejected = True
            if position + ROTATION_WEIGHT * rotation < closest[0] + ROTATION_WEIGHT * closest[1]:
                closest = position, rotation

        names = ", ".join(str(name) for name in locked) if locked else "none"
        if rejected:
            raise MotionIKError(f"No checked {self.arm} arm path to the TCP pose with joint locks [{names}]")
        raise MotionIKError(
            f"{self.arm} Baxter TCP pose is unreachable with joint locks [{names}] "
            f"(closest errors {closest[0]:.4f} m, {closest[1]:.4f} rad)"
        )
