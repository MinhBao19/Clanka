from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


# =====================================================================
# Result structures
# =====================================================================

@dataclass(frozen=True)
class ArmSkeleton:
    """
    Three-point arm skeleton.

    Points are ordered:

        shoulder -> elbow -> wrist
    """

    shoulder: FloatArray
    elbow: FloatArray
    wrist: FloatArray

    @property
    def points(self) -> FloatArray:
        return np.stack(
            (
                self.shoulder,
                self.elbow,
                self.wrist,
            ),
            axis=0,
        )

    @property
    def upper_arm_vector(self) -> FloatArray:
        return self.elbow - self.shoulder

    @property
    def forearm_vector(self) -> FloatArray:
        return self.wrist - self.elbow

    @property
    def upper_arm_length(self) -> float:
        return float(
            np.linalg.norm(
                self.upper_arm_vector
            )
        )

    @property
    def forearm_length(self) -> float:
        return float(
            np.linalg.norm(
                self.forearm_vector
            )
        )

    @property
    def arm_length(self) -> float:
        return (
            self.upper_arm_length
            + self.forearm_length
        )


@dataclass(frozen=True)
class AlignedArmPair:
    """
    Human and robot arms represented in a common normalised space.
    """

    human: ArmSkeleton
    robot: ArmSkeleton

    human_scale: float
    robot_scale: float


# =====================================================================
# Skeleton construction
# =====================================================================

def make_arm_skeleton(
    shoulder: ArrayLike,
    elbow: ArrayLike,
    wrist: ArrayLike,
) -> ArmSkeleton:
    """
    Construct and validate an arm skeleton.
    """

    return ArmSkeleton(
        shoulder=_point(
            shoulder,
            "shoulder",
        ),
        elbow=_point(
            elbow,
            "elbow",
        ),
        wrist=_point(
            wrist,
            "wrist",
        ),
    )


# =====================================================================
# Normalisation
# =====================================================================

def normalise_arm(
    skeleton: ArmSkeleton,
) -> tuple[ArmSkeleton, float]:
    """
    Convert an arm into shoulder-relative, unit-arm-length coordinates.

    The shoulder becomes:

        [0, 0, 0]

    and all points are divided by:

        upper_arm_length + forearm_length

    This removes global translation and absolute body/robot scale while
    preserving arm geometry.
    """

    scale = skeleton.arm_length

    if scale <= _EPSILON:
        raise ValueError(
            "Cannot normalise an arm with near-zero total length."
        )

    shoulder = np.zeros(
        3,
        dtype=np.float64,
    )

    elbow = (
        skeleton.elbow
        - skeleton.shoulder
    ) / scale

    wrist = (
        skeleton.wrist
        - skeleton.shoulder
    ) / scale

    return (
        ArmSkeleton(
            shoulder=shoulder,
            elbow=elbow,
            wrist=wrist,
        ),
        scale,
    )


# =====================================================================
# Human/robot alignment
# =====================================================================

def align_arm_pair(
    human: ArmSkeleton,
    robot: ArmSkeleton,
) -> AlignedArmPair:
    """
    Place human and robot arm skeletons into the common comparison space.

    Each skeleton is:

        1. translated so its shoulder is the origin;
        2. scaled by its own total arm length.

    No rotational alignment is performed here.

    Therefore both inputs must already use the same axis convention before
    this function is called.
    """

    human_normalised, human_scale = normalise_arm(
        human
    )

    robot_normalised, robot_scale = normalise_arm(
        robot
    )

    return AlignedArmPair(
        human=human_normalised,
        robot=robot_normalised,
        human_scale=human_scale,
        robot_scale=robot_scale,
    )


# =====================================================================
# Helpers
# =====================================================================

def _point(
    value: ArrayLike,
    name: str,
) -> FloatArray:

    point = np.asarray(
        value,
        dtype=np.float64,
    )

    if point.shape != (3,):
        raise ValueError(
            f"{name} must have shape (3,), "
            f"received {point.shape}."
        )

    if not np.all(
        np.isfinite(point)
    ):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    return point.copy()