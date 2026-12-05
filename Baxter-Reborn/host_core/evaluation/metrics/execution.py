from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


# =====================================================================
# Result structures
# =====================================================================

@dataclass(frozen=True)
class ExecutionMetrics:
    """
    Joint-space execution error between controller commands and measured
    robot joint positions.

    All angular quantities are in radians.
    """

    sample_count: int
    joint_count: int

    rmse_rad: float
    mean_absolute_error_rad: float
    median_absolute_error_rad: float
    maximum_absolute_error_rad: float

    p90_absolute_error_rad: float
    p95_absolute_error_rad: float

    per_joint_rmse_rad: FloatArray
    per_joint_mean_absolute_error_rad: FloatArray
    per_joint_maximum_absolute_error_rad: FloatArray

    def as_dict(self) -> Dict[str, object]:
        return {
            "sample_count":
                self.sample_count,

            "joint_count":
                self.joint_count,

            "rmse_rad":
                self.rmse_rad,

            "mean_absolute_error_rad":
                self.mean_absolute_error_rad,

            "median_absolute_error_rad":
                self.median_absolute_error_rad,

            "maximum_absolute_error_rad":
                self.maximum_absolute_error_rad,

            "p90_absolute_error_rad":
                self.p90_absolute_error_rad,

            "p95_absolute_error_rad":
                self.p95_absolute_error_rad,

            "per_joint_rmse_rad":
                self.per_joint_rmse_rad.tolist(),

            "per_joint_mean_absolute_error_rad":
                self.per_joint_mean_absolute_error_rad.tolist(),

            "per_joint_maximum_absolute_error_rad":
                self.per_joint_maximum_absolute_error_rad.tolist(),
        }


# =====================================================================
# Main metric
# =====================================================================

def execution_metrics(
    commanded_joints: ArrayLike,
    measured_joints: ArrayLike,
) -> ExecutionMetrics:
    """
    Compare controller joint commands against measured robot joints.

    Parameters
    ----------
    commanded_joints:
        NxJ commanded joint trajectory.

    measured_joints:
        NxJ measured robot joint trajectory.

    Notes
    -----
    The trajectories must already be temporally paired/aligned.

    This function intentionally performs no interpolation or lag correction.
    """

    commanded = _as_joint_trajectory(
        commanded_joints,
        "commanded_joints",
    )

    measured = _as_joint_trajectory(
        measured_joints,
        "measured_joints",
    )

    if commanded.shape != measured.shape:
        raise ValueError(
            "commanded_joints and measured_joints must "
            "have the same shape; "
            f"received {commanded.shape} and "
            f"{measured.shape}."
        )

    if len(commanded) == 0:
        raise ValueError(
            "Joint trajectories cannot be empty."
        )

    error = (
        measured
        - commanded
    )

    absolute_error = np.abs(
        error
    )

    squared_error = np.square(
        error
    )

    # -----------------------------------------------------------------
    # Overall metrics
    # -----------------------------------------------------------------

    rmse = float(
        np.sqrt(
            np.mean(
                squared_error
            )
        )
    )

    mean_absolute_error = float(
        np.mean(
            absolute_error
        )
    )

    median_absolute_error = float(
        np.median(
            absolute_error
        )
    )

    maximum_absolute_error = float(
        np.max(
            absolute_error
        )
    )

    p90_absolute_error = float(
        np.percentile(
            absolute_error,
            90.0,
        )
    )

    p95_absolute_error = float(
        np.percentile(
            absolute_error,
            95.0,
        )
    )

    # -----------------------------------------------------------------
    # Per-joint metrics
    # -----------------------------------------------------------------

    per_joint_rmse = np.sqrt(
        np.mean(
            squared_error,
            axis=0,
        )
    )

    per_joint_mean_absolute_error = np.mean(
        absolute_error,
        axis=0,
    )

    per_joint_maximum_absolute_error = np.max(
        absolute_error,
        axis=0,
    )

    return ExecutionMetrics(
        sample_count=len(commanded),
        joint_count=commanded.shape[1],

        rmse_rad=rmse,

        mean_absolute_error_rad=
            mean_absolute_error,

        median_absolute_error_rad=
            median_absolute_error,

        maximum_absolute_error_rad=
            maximum_absolute_error,

        p90_absolute_error_rad=
            p90_absolute_error,

        p95_absolute_error_rad=
            p95_absolute_error,

        per_joint_rmse_rad=
            per_joint_rmse.astype(
                np.float64
            ),

        per_joint_mean_absolute_error_rad=
            per_joint_mean_absolute_error.astype(
                np.float64
            ),

        per_joint_maximum_absolute_error_rad=
            per_joint_maximum_absolute_error.astype(
                np.float64
            ),
    )


# =====================================================================
# Raw error
# =====================================================================

def joint_error(
    commanded_joints: ArrayLike,
    measured_joints: ArrayLike,
) -> FloatArray:
    """
    Return signed joint tracking error:

        measured - commanded

    Shape:
        NxJ
    """

    commanded = _as_joint_trajectory(
        commanded_joints,
        "commanded_joints",
    )

    measured = _as_joint_trajectory(
        measured_joints,
        "measured_joints",
    )

    if commanded.shape != measured.shape:
        raise ValueError(
            "commanded_joints and measured_joints "
            "must have the same shape."
        )

    return (
        measured
        - commanded
    )


def absolute_joint_error(
    commanded_joints: ArrayLike,
    measured_joints: ArrayLike,
) -> FloatArray:
    """
    Return absolute joint tracking error.

    Shape:
        NxJ
    """

    return np.abs(
        joint_error(
            commanded_joints,
            measured_joints,
        )
    )


# =====================================================================
# Validation
# =====================================================================

def _as_joint_trajectory(
    value: ArrayLike,
    name: str,
) -> FloatArray:

    array = np.asarray(
        value,
        dtype=np.float64,
    )

    if array.ndim != 2:
        raise ValueError(
            f"{name} must be an NxJ array."
        )

    if array.shape[1] < 1:
        raise ValueError(
            f"{name} must contain at least one joint."
        )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    return array