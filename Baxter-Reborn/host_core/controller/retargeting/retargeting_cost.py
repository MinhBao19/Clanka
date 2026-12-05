from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from controller.controller_config import ControllerConfig
from controller.retargeting.baxter_arm_model import (
    BaxterArmModel,
    BaxterForwardKinematicsResult,
)
from controller.retargeting.polyline_distance import (
    SkeletonDistanceResult,
    bidirectional_skeleton_error,
)


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12
_NUMBER_OF_ARM_LANDMARKS = 3


# =====================================================================
# Result structure
# =====================================================================

@dataclass(frozen=True)
class RetargetingCostBreakdown:
    total_cost: float

    skeleton_error: float
    skeleton_cost: float

    landmark_cost: float
    direction_cost: float

    upper_direction_error: float
    forearm_direction_error: float

    orientation_error: float
    orientation_cost: float

    motion_cost: float
    joint_centre_cost: float
    velocity_cost: float

    weighted_skeleton_cost: float
    weighted_landmark_cost: float
    weighted_direction_cost: float
    weighted_orientation_cost: float
    weighted_motion_cost: float
    weighted_joint_centre_cost: float
    weighted_velocity_cost: float

    skeleton_distance: SkeletonDistanceResult
    forward_kinematics: BaxterForwardKinematicsResult

    def as_dict(self) -> Dict[str, float]:
        return {
            "total_cost": float(self.total_cost),
            "skeleton_error": float(self.skeleton_error),
            "skeleton_cost": float(self.skeleton_cost),
            "landmark_cost": float(self.landmark_cost),
            "direction_cost": float(self.direction_cost),
            "upper_direction_error": float(self.upper_direction_error),
            "forearm_direction_error": float(self.forearm_direction_error),
            "orientation_error": float(self.orientation_error),
            "orientation_cost": float(self.orientation_cost),
            "motion_cost": float(self.motion_cost),
            "joint_centre_cost": float(self.joint_centre_cost),
            "velocity_cost": float(self.velocity_cost),
            "weighted_skeleton_cost": float(self.weighted_skeleton_cost),
            "weighted_landmark_cost": float(self.weighted_landmark_cost),
            "weighted_direction_cost": float(self.weighted_direction_cost),
            "weighted_orientation_cost": float(self.weighted_orientation_cost),
            "weighted_motion_cost": float(self.weighted_motion_cost),
            "weighted_joint_centre_cost": float(self.weighted_joint_centre_cost),
            "weighted_velocity_cost": float(self.weighted_velocity_cost),
        }


# =====================================================================
# Retargeting cost
# =====================================================================

class RetargetingCost:
    """
    OCRA-style human-to-Baxter retargeting objective.

    Joint vector:

        q = [s0, s1, e0, e1, w0, w1, w2]

    Total objective:

        J =
            w_skeleton    * J_skeleton
          + w_landmark    * J_landmark
          + w_direction   * J_direction
          + w_orientation * J_orientation
          + w_motion      * J_motion
          + w_jointcentre * J_jointcentre
          + w_velocity    * J_velocity

    All weights and limits come from controller.yaml.
    """

    def __init__(self, config: ControllerConfig, robot_model: BaxterArmModel) -> None:
        self.config = config.retargeting_cost
        self.robot_model = robot_model

        self.weights = self.config.weights

        self.maximum_joint_step = np.asarray(
            self.config.maximum_joint_step,
            dtype=np.float64,
        ).copy()

        self.joint_ranges = robot_model.joint_ranges
        self.joint_centres = robot_model.joint_centres

        self._validate_config()

    # =================================================================
    # Public evaluation
    # =================================================================

    def evaluate(
        self,
        joint_values: ArrayLike,
        human_skeleton: ArrayLike,
        previous_joint_values: Optional[ArrayLike] = None,
        desired_hand_rotation: Optional[ArrayLike] = None,
    ) -> RetargetingCostBreakdown:
        """
        Evaluate all cost terms for one candidate Baxter pose.
        """

        q = self.robot_model.as_joint_vector(joint_values)
        human_chain = self._as_skeleton(human_skeleton, "human_skeleton")

        if human_chain.shape[0] < _NUMBER_OF_ARM_LANDMARKS:
            raise ValueError("human_skeleton must contain at least shoulder, elbow, and wrist.")

        fk = self.robot_model.forward_kinematics(q, clamp_to_limits=False)

        robot_skeleton = self._select_robot_skeleton(fk)

        if robot_skeleton.shape[0] < _NUMBER_OF_ARM_LANDMARKS:
            raise ValueError("Robot skeleton must contain at least shoulder, elbow, and wrist.")

        human_arm = human_chain[:_NUMBER_OF_ARM_LANDMARKS]
        robot_arm = robot_skeleton[:_NUMBER_OF_ARM_LANDMARKS]

        skeleton_distance = bidirectional_skeleton_error(
            source=human_arm,
            target=robot_arm,
        )

        skeleton_error = float(skeleton_distance.normalized_error)
        skeleton_cost = skeleton_error * skeleton_error

        landmark_cost = self._landmark_cost(human_arm, robot_arm)

        upper_direction_error, forearm_direction_error, direction_cost = (
            self._direction_cost(human_arm, robot_arm)
        )

        orientation_error = self._orientation_error(
            robot_rotation=fk.end_effector_rotation,
            desired_rotation=desired_hand_rotation,
        )

        orientation_cost = orientation_error * orientation_error

        if previous_joint_values is None:
            motion_cost = 0.0
            velocity_cost = 0.0
        else:
            previous_q = self.robot_model.as_joint_vector(previous_joint_values)
            motion_cost = self._motion_cost(q, previous_q)
            velocity_cost = self._velocity_cost(q, previous_q)

        joint_centre_cost = self._joint_centre_cost(q)

        weighted_skeleton_cost = self.weights.skeleton * skeleton_cost
        weighted_landmark_cost = self.weights.landmark * landmark_cost
        weighted_direction_cost = self.weights.direction * direction_cost
        weighted_orientation_cost = self.weights.orientation * orientation_cost
        weighted_motion_cost = self.weights.motion * motion_cost
        weighted_joint_centre_cost = self.weights.joint_centre * joint_centre_cost
        weighted_velocity_cost = self.weights.velocity * velocity_cost

        total_cost = float(
            weighted_skeleton_cost
            + weighted_landmark_cost
            + weighted_direction_cost
            + weighted_orientation_cost
            + weighted_motion_cost
            + weighted_joint_centre_cost
            + weighted_velocity_cost
        )

        if not np.isfinite(total_cost):
            raise ValueError("Retargeting objective produced a non-finite value.")

        return RetargetingCostBreakdown(
            total_cost=total_cost,
            skeleton_error=float(skeleton_error),
            skeleton_cost=float(skeleton_cost),
            landmark_cost=float(landmark_cost),
            direction_cost=float(direction_cost),
            upper_direction_error=float(upper_direction_error),
            forearm_direction_error=float(forearm_direction_error),
            orientation_error=float(orientation_error),
            orientation_cost=float(orientation_cost),
            motion_cost=float(motion_cost),
            joint_centre_cost=float(joint_centre_cost),
            velocity_cost=float(velocity_cost),
            weighted_skeleton_cost=float(weighted_skeleton_cost),
            weighted_landmark_cost=float(weighted_landmark_cost),
            weighted_direction_cost=float(weighted_direction_cost),
            weighted_orientation_cost=float(weighted_orientation_cost),
            weighted_motion_cost=float(weighted_motion_cost),
            weighted_joint_centre_cost=float(weighted_joint_centre_cost),
            weighted_velocity_cost=float(weighted_velocity_cost),
            skeleton_distance=skeleton_distance,
            forward_kinematics=fk,
        )

    def objective(
        self,
        joint_values: ArrayLike,
        human_skeleton: ArrayLike,
        previous_joint_values: Optional[ArrayLike] = None,
        desired_hand_rotation: Optional[ArrayLike] = None,
    ) -> float:
        """
        Scalar wrapper for scipy.optimize.minimize().
        """

        return self.evaluate(
            joint_values=joint_values,
            human_skeleton=human_skeleton,
            previous_joint_values=previous_joint_values,
            desired_hand_rotation=desired_hand_rotation,
        ).total_cost

    # =================================================================
    # Geometric cost terms
    # =================================================================

    @staticmethod
    def _landmark_cost(human_arm: FloatArray, robot_arm: FloatArray) -> float:
        difference = human_arm - robot_arm

        return float(np.mean(np.sum(difference * difference, axis=1)))

    def _direction_cost(
        self,
        human_arm: FloatArray,
        robot_arm: FloatArray,
    ) -> tuple[float, float, float]:
        human_upper = human_arm[1] - human_arm[0]
        human_forearm = human_arm[2] - human_arm[1]

        robot_upper = robot_arm[1] - robot_arm[0]
        robot_forearm = robot_arm[2] - robot_arm[1]

        upper_error = self._direction_error(human_upper, robot_upper)
        forearm_error = self._direction_error(human_forearm, robot_forearm)

        return upper_error, forearm_error, 0.5 * (upper_error + forearm_error)

    @staticmethod
    def _direction_error(first: FloatArray, second: FloatArray) -> float:
        first_norm = float(np.linalg.norm(first))
        second_norm = float(np.linalg.norm(second))

        if first_norm <= _EPSILON or second_norm <= _EPSILON:
            raise ValueError("Cannot compare a zero-length arm segment.")

        cosine = float(np.dot(first, second) / (first_norm * second_norm))
        cosine = float(np.clip(cosine, -1.0, 1.0))

        return float(1.0 - cosine)

    def _orientation_error(
        self,
        robot_rotation: FloatArray,
        desired_rotation: Optional[ArrayLike],
    ) -> float:
        """
        Return normalized SO(3) angular error in [0, 1].

        0 = same orientation
        1 = pi radians apart
        """

        if self.weights.orientation <= 0.0:
            return 0.0

        if desired_rotation is None:
            raise ValueError(
                "desired_hand_rotation is required when retargeting_cost.weights.orientation > 0."
            )

        desired = self._as_rotation_matrix(desired_rotation, "desired_hand_rotation")
        robot = self._as_rotation_matrix(robot_rotation, "robot_rotation")

        relative_rotation = desired @ robot.T

        cosine_angle = float((np.trace(relative_rotation) - 1.0) * 0.5)
        cosine_angle = float(np.clip(cosine_angle, -1.0, 1.0))

        angle = float(np.arccos(cosine_angle))

        return float(angle / np.pi)

    # =================================================================
    # Temporal and regularisation terms
    # =================================================================

    def _motion_cost(self, candidate: FloatArray, previous: FloatArray) -> float:
        difference = candidate - previous

        if self.config.normalize_motion_by_joint_range:
            difference = difference / np.maximum(self.joint_ranges, _EPSILON)

        return float(np.mean(difference * difference))

    def _velocity_cost(self, candidate: FloatArray, previous: FloatArray) -> float:
        step = np.abs(candidate - previous)
        excess = np.maximum(step - self.maximum_joint_step, 0.0)

        if self.config.normalize_velocity_by_joint_range:
            excess = excess / np.maximum(self.joint_ranges, _EPSILON)

        return float(np.mean(excess * excess))

    def _joint_centre_cost(self, joint_values: FloatArray) -> float:
        half_ranges = 0.5 * self.joint_ranges

        normalized = (
            joint_values - self.joint_centres
        ) / np.maximum(half_ranges, _EPSILON)

        return float(np.mean(normalized * normalized))

    # =================================================================
    # Robot skeleton selection
    # =================================================================

    def _select_robot_skeleton(
        self,
        fk: BaxterForwardKinematicsResult,
    ) -> FloatArray:
        if self.config.robot_skeleton_mode == "reduced":
            return fk.reduced_skeleton

        if self.config.robot_skeleton_mode == "full":
            return fk.full_skeleton

        raise RuntimeError(
            f"Unsupported robot_skeleton_mode '{self.config.robot_skeleton_mode}'."
        )

    # =================================================================
    # Validation
    # =================================================================

    def _validate_config(self) -> None:
        weight_values = np.asarray(
            [
                self.weights.skeleton,
                self.weights.landmark,
                self.weights.direction,
                self.weights.orientation,
                self.weights.motion,
                self.weights.joint_centre,
                self.weights.velocity,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(weight_values)):
            raise ValueError("Retargeting cost weights must be finite.")

        if np.any(weight_values < 0.0):
            raise ValueError("Retargeting cost weights must be non-negative.")

        if float(np.sum(weight_values)) <= 0.0:
            raise ValueError("At least one retargeting cost weight must be positive.")

        if self.maximum_joint_step.shape != (self.robot_model.number_of_joints,):
            raise ValueError(
                f"maximum_joint_step must have shape ({self.robot_model.number_of_joints},)."
            )

        if np.any(self.maximum_joint_step <= 0.0):
            raise ValueError("maximum_joint_step values must all be positive.")

        if self.config.robot_skeleton_mode not in {"reduced", "full"}:
            raise ValueError("robot_skeleton_mode must be 'reduced' or 'full'.")

    # =================================================================
    # Conversion helpers
    # =================================================================

    @staticmethod
    def _as_skeleton(value: ArrayLike, name: str) -> FloatArray:
        skeleton = np.asarray(value, dtype=np.float64)

        if skeleton.ndim != 2 or skeleton.shape[1] != 3:
            raise ValueError(
                f"{name} must have shape (N, 3), received {skeleton.shape}."
            )

        if not np.all(np.isfinite(skeleton)):
            raise ValueError(f"{name} contains NaN or infinite values.")

        return skeleton

    @staticmethod
    def _as_rotation_matrix(value: ArrayLike, name: str) -> FloatArray:
        matrix = np.asarray(value, dtype=np.float64)

        if matrix.shape != (3, 3):
            raise ValueError(
                f"{name} must have shape (3, 3), received {matrix.shape}."
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} contains NaN or infinite values.")

        identity = np.eye(3, dtype=np.float64)

        if not np.allclose(matrix.T @ matrix, identity, atol=1.0e-5):
            raise ValueError(f"{name} must be orthonormal.")

        determinant = float(np.linalg.det(matrix))

        if not np.isclose(determinant, 1.0, atol=1.0e-5):
            raise ValueError(
                f"{name} must have determinant +1, received {determinant}."
            )

        return matrix