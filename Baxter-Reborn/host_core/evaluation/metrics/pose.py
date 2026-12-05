from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from numpy.typing import ArrayLike

from evaluation.alignment import (
    AlignedArmPair,
    ArmSkeleton,
)


_EPSILON = 1.0e-12


# =====================================================================
# Result structure
# =====================================================================

@dataclass(frozen=True)
class PoseMetrics:
    """
    Pose-replication error for one human/robot arm pair.

    Position errors are measured in the normalised arm space and are
    therefore dimensionless.

    Angular errors are measured in degrees.
    """

    elbow_position_error: float
    wrist_position_error: float
    mean_position_error: float

    upper_arm_direction_error_deg: float
    forearm_direction_error_deg: float

    human_elbow_angle_deg: float
    robot_elbow_angle_deg: float
    elbow_angle_error_deg: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "elbow_position_error": self.elbow_position_error,
            "wrist_position_error": self.wrist_position_error,
            "mean_position_error": self.mean_position_error,

            "upper_arm_direction_error_deg":
                self.upper_arm_direction_error_deg,

            "forearm_direction_error_deg":
                self.forearm_direction_error_deg,

            "human_elbow_angle_deg":
                self.human_elbow_angle_deg,

            "robot_elbow_angle_deg":
                self.robot_elbow_angle_deg,

            "elbow_angle_error_deg":
                self.elbow_angle_error_deg,
        }


# =====================================================================
# Main metric
# =====================================================================

def pose_metrics(
    aligned: AlignedArmPair,
) -> PoseMetrics:
    """
    Calculate pose-replication metrics for one aligned human/robot pair.
    """

    human = aligned.human
    robot = aligned.robot

    # -----------------------------------------------------------------
    # Position
    # -----------------------------------------------------------------

    elbow_position_error = _distance(
        human.elbow,
        robot.elbow,
    )

    wrist_position_error = _distance(
        human.wrist,
        robot.wrist,
    )

    mean_position_error = float(
        np.mean(
            (
                elbow_position_error,
                wrist_position_error,
            )
        )
    )

    # -----------------------------------------------------------------
    # Segment direction
    # -----------------------------------------------------------------

    upper_arm_direction_error = vector_angle_deg(
        human.upper_arm_vector,
        robot.upper_arm_vector,
    )

    forearm_direction_error = vector_angle_deg(
        human.forearm_vector,
        robot.forearm_vector,
    )

    # -----------------------------------------------------------------
    # Elbow configuration
    # -----------------------------------------------------------------

    human_elbow_angle = elbow_angle_deg(
        human
    )

    robot_elbow_angle = elbow_angle_deg(
        robot
    )

    elbow_angle_error = abs(
        human_elbow_angle
        - robot_elbow_angle
    )

    return PoseMetrics(
        elbow_position_error=elbow_position_error,
        wrist_position_error=wrist_position_error,
        mean_position_error=mean_position_error,

        upper_arm_direction_error_deg=
            upper_arm_direction_error,

        forearm_direction_error_deg=
            forearm_direction_error,

        human_elbow_angle_deg=
            human_elbow_angle,

        robot_elbow_angle_deg=
            robot_elbow_angle,

        elbow_angle_error_deg=
            elbow_angle_error,
    )


# =====================================================================
# Individual metrics
# =====================================================================

def elbow_angle_deg(
    skeleton: ArmSkeleton,
) -> float:
    """
    Calculate the internal elbow angle.

    180 degrees:
        straight arm

    Smaller values:
        increasingly bent arm
    """

    elbow_to_shoulder = (
        skeleton.shoulder
        - skeleton.elbow
    )

    elbow_to_wrist = (
        skeleton.wrist
        - skeleton.elbow
    )

    return vector_angle_deg(
        elbow_to_shoulder,
        elbow_to_wrist,
    )


def vector_angle_deg(
    first: ArrayLike,
    second: ArrayLike,
) -> float:
    """
    Return the unsigned angle between two 3D vectors in degrees.
    """

    first_vector = np.asarray(
        first,
        dtype=np.float64,
    )

    second_vector = np.asarray(
        second,
        dtype=np.float64,
    )

    if first_vector.shape != (3,):
        raise ValueError(
            "first must have shape (3,)."
        )

    if second_vector.shape != (3,):
        raise ValueError(
            "second must have shape (3,)."
        )

    first_norm = float(
        np.linalg.norm(first_vector)
    )

    second_norm = float(
        np.linalg.norm(second_vector)
    )

    if (
        first_norm <= _EPSILON
        or second_norm <= _EPSILON
    ):
        raise ValueError(
            "Cannot calculate an angle from a "
            "near-zero vector."
        )

    cosine = float(
        np.dot(
            first_vector,
            second_vector,
        )
        / (
            first_norm
            * second_norm
        )
    )

    cosine = float(
        np.clip(
            cosine,
            -1.0,
            1.0,
        )
    )

    return float(
        np.degrees(
            np.arccos(cosine)
        )
    )


# =====================================================================
# Helpers
# =====================================================================

def _distance(
    first: ArrayLike,
    second: ArrayLike,
) -> float:

    first_point = np.asarray(
        first,
        dtype=np.float64,
    )

    second_point = np.asarray(
        second,
        dtype=np.float64,
    )

    if (
        first_point.shape != (3,)
        or second_point.shape != (3,)
    ):
        raise ValueError(
            "Position vectors must have shape (3,)."
        )

    return float(
        np.linalg.norm(
            first_point
            - second_point
        )
    )