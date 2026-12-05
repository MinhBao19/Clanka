from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


# =====================================================================
# Result structure
# =====================================================================

@dataclass(frozen=True)
class TrajectoryMetrics:
    """
    Spatial comparison between two aligned trajectories.

    The trajectories must already:
        - represent the same semantic point;
        - use the same coordinate convention;
        - be spatially normalised if required;
        - be sampled at corresponding timestamps.
    """

    sample_count: int

    rmse: float
    mean_error: float
    median_error: float
    maximum_error: float
    p90_error: float
    p95_error: float

    reference_path_length: float
    robot_path_length: float
    path_length_ratio: float

    mean_direction_error_deg: float
    median_direction_error_deg: float

    def as_dict(self) -> Dict[str, float | int]:
        return {
            "sample_count": self.sample_count,

            "rmse": self.rmse,
            "mean_error": self.mean_error,
            "median_error": self.median_error,
            "maximum_error": self.maximum_error,
            "p90_error": self.p90_error,
            "p95_error": self.p95_error,

            "reference_path_length":
                self.reference_path_length,

            "robot_path_length":
                self.robot_path_length,

            "path_length_ratio":
                self.path_length_ratio,

            "mean_direction_error_deg":
                self.mean_direction_error_deg,

            "median_direction_error_deg":
                self.median_direction_error_deg,
        }


# =====================================================================
# Main metric
# =====================================================================

def trajectory_metrics(
    reference_trajectory: ArrayLike,
    robot_trajectory: ArrayLike,
    minimum_motion: float = 1.0e-6,
) -> TrajectoryMetrics:
    """
    Compare corresponding reference and robot trajectories.

    Parameters
    ----------
    reference_trajectory:
        NxD reference trajectory.

    robot_trajectory:
        NxD robot trajectory.

    minimum_motion:
        Minimum displacement required for a trajectory step to contribute
        to direction-error calculations.

        This prevents almost-static samples from producing unstable
        direction angles.

    Notes
    -----
    This function does NOT perform temporal alignment or interpolation.

    Both trajectories must already contain corresponding samples.
    """

    reference = _as_trajectory(
        reference_trajectory,
        "reference_trajectory",
    )

    robot = _as_trajectory(
        robot_trajectory,
        "robot_trajectory",
    )

    if reference.shape != robot.shape:
        raise ValueError(
            "reference_trajectory and robot_trajectory "
            "must have the same shape; "
            f"received {reference.shape} and {robot.shape}."
        )

    if len(reference) < 2:
        raise ValueError(
            "At least two trajectory samples are required."
        )

    if (
        not np.isfinite(minimum_motion)
        or minimum_motion < 0.0
    ):
        raise ValueError(
            "minimum_motion must be finite and non-negative."
        )

    # -----------------------------------------------------------------
    # Point-wise trajectory error
    # -----------------------------------------------------------------

    error_vectors = (
        robot
        - reference
    )

    point_errors = np.linalg.norm(
        error_vectors,
        axis=1,
    )

    rmse = float(
        np.sqrt(
            np.mean(
                np.square(point_errors)
            )
        )
    )

    # -----------------------------------------------------------------
    # Path lengths
    # -----------------------------------------------------------------

    reference_path_length = path_length(
        reference
    )

    robot_path_length = path_length(
        robot
    )

    if reference_path_length <= _EPSILON:
        path_length_ratio = float("nan")
    else:
        path_length_ratio = (
            robot_path_length
            / reference_path_length
        )

    # -----------------------------------------------------------------
    # Motion direction
    # -----------------------------------------------------------------

    direction_errors = trajectory_direction_errors(
        reference,
        robot,
        minimum_motion=minimum_motion,
    )

    if direction_errors.size == 0:
        mean_direction_error = float("nan")
        median_direction_error = float("nan")
    else:
        mean_direction_error = float(
            np.mean(direction_errors)
        )

        median_direction_error = float(
            np.median(direction_errors)
        )

    return TrajectoryMetrics(
        sample_count=len(reference),

        rmse=rmse,
        mean_error=float(
            np.mean(point_errors)
        ),
        median_error=float(
            np.median(point_errors)
        ),
        maximum_error=float(
            np.max(point_errors)
        ),
        p90_error=float(
            np.percentile(
                point_errors,
                90.0,
            )
        ),
        p95_error=float(
            np.percentile(
                point_errors,
                95.0,
            )
        ),

        reference_path_length=
            reference_path_length,

        robot_path_length=
            robot_path_length,

        path_length_ratio=float(
            path_length_ratio
        ),

        mean_direction_error_deg=
            mean_direction_error,

        median_direction_error_deg=
            median_direction_error,
    )


# =====================================================================
# Path length
# =====================================================================

def path_length(
    trajectory: ArrayLike,
) -> float:
    """
    Total distance travelled through the trajectory.
    """

    points = _as_trajectory(
        trajectory,
        "trajectory",
    )

    if len(points) < 2:
        return 0.0

    displacement = np.diff(
        points,
        axis=0,
    )

    segment_lengths = np.linalg.norm(
        displacement,
        axis=1,
    )

    return float(
        np.sum(
            segment_lengths
        )
    )


# =====================================================================
# Direction error
# =====================================================================

def trajectory_direction_errors(
    reference_trajectory: ArrayLike,
    robot_trajectory: ArrayLike,
    minimum_motion: float = 1.0e-6,
) -> FloatArray:
    """
    Calculate the angular difference between corresponding movement steps.

    Returns one angle, in degrees, for each pair of sufficiently large
    reference/robot displacements.
    """

    reference = _as_trajectory(
        reference_trajectory,
        "reference_trajectory",
    )

    robot = _as_trajectory(
        robot_trajectory,
        "robot_trajectory",
    )

    if reference.shape != robot.shape:
        raise ValueError(
            "Trajectories must have the same shape."
        )

    if len(reference) < 2:
        return np.empty(
            0,
            dtype=np.float64,
        )

    reference_steps = np.diff(
        reference,
        axis=0,
    )

    robot_steps = np.diff(
        robot,
        axis=0,
    )

    reference_magnitudes = np.linalg.norm(
        reference_steps,
        axis=1,
    )

    robot_magnitudes = np.linalg.norm(
        robot_steps,
        axis=1,
    )

    valid = (
        (reference_magnitudes > minimum_motion)
        & (robot_magnitudes > minimum_motion)
    )

    if not np.any(valid):
        return np.empty(
            0,
            dtype=np.float64,
        )

    reference_valid = reference_steps[valid]
    robot_valid = robot_steps[valid]

    denominator = (
        reference_magnitudes[valid]
        * robot_magnitudes[valid]
    )

    cosine = np.sum(
        reference_valid
        * robot_valid,
        axis=1,
    ) / denominator

    cosine = np.clip(
        cosine,
        -1.0,
        1.0,
    )

    return np.degrees(
        np.arccos(cosine)
    ).astype(
        np.float64
    )


# =====================================================================
# Point-wise errors
# =====================================================================

def point_errors(
    reference_trajectory: ArrayLike,
    robot_trajectory: ArrayLike,
) -> FloatArray:
    """
    Euclidean error for every corresponding trajectory sample.
    """

    reference = _as_trajectory(
        reference_trajectory,
        "reference_trajectory",
    )

    robot = _as_trajectory(
        robot_trajectory,
        "robot_trajectory",
    )

    if reference.shape != robot.shape:
        raise ValueError(
            "Trajectories must have the same shape."
        )

    return np.linalg.norm(
        robot - reference,
        axis=1,
    )


# =====================================================================
# Validation
# =====================================================================

def _as_trajectory(
    value: ArrayLike,
    name: str,
) -> FloatArray:

    array = np.asarray(
        value,
        dtype=np.float64,
    )

    if array.ndim != 2:
        raise ValueError(
            f"{name} must be an NxD array."
        )

    if array.shape[1] < 1:
        raise ValueError(
            f"{name} must contain at least one dimension."
        )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    return array