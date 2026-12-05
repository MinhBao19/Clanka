from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


# =====================================================================
# Result structures
# =====================================================================

@dataclass(frozen=True)
class DerivativeSeries:
    """
    Velocity, acceleration and jerk calculated using the actual timestamps.
    """

    timestamps: FloatArray

    velocity: FloatArray
    acceleration: FloatArray
    jerk: FloatArray


@dataclass(frozen=True)
class SmoothnessMetrics:
    """
    Summary smoothness metrics for a trajectory.

    Works for:
        - joint trajectories: NxJ
        - Cartesian trajectories: Nx3
    """

    sample_count: int
    duration_seconds: float

    rms_velocity: float
    peak_velocity: float

    rms_acceleration: float
    peak_acceleration: float

    rms_jerk: float
    peak_jerk: float

    integrated_squared_jerk: float

    def as_dict(self) -> Dict[str, float | int]:
        return {
            "sample_count": self.sample_count,
            "duration_seconds": self.duration_seconds,

            "rms_velocity": self.rms_velocity,
            "peak_velocity": self.peak_velocity,

            "rms_acceleration": self.rms_acceleration,
            "peak_acceleration": self.peak_acceleration,

            "rms_jerk": self.rms_jerk,
            "peak_jerk": self.peak_jerk,

            "integrated_squared_jerk":
                self.integrated_squared_jerk,
        }


# =====================================================================
# Public API
# =====================================================================

def smoothness_metrics(
    timestamps: ArrayLike,
    trajectory: ArrayLike,
) -> SmoothnessMetrics:
    """
    Evaluate the smoothness of a trajectory.

    Parameters
    ----------
    timestamps:
        N timestamps in seconds.

    trajectory:
        NxD trajectory.

        Examples:

            Nx7:
                Baxter joint positions

            Nx3:
                Cartesian wrist/end-effector positions

    Returns
    -------
    SmoothnessMetrics
        Velocity, acceleration and jerk based smoothness measures.
    """

    times, positions = _validate_trajectory(
        timestamps,
        trajectory,
    )

    derivatives = calculate_derivatives(
        times,
        positions,
    )

    velocity_magnitude = _row_magnitude(
        derivatives.velocity
    )

    acceleration_magnitude = _row_magnitude(
        derivatives.acceleration
    )

    jerk_magnitude = _row_magnitude(
        derivatives.jerk
    )

    duration = float(
        times[-1] - times[0]
    )

    integrated_squared_jerk = float(
        np.trapezoid(
            jerk_magnitude ** 2,
            x=derivatives.timestamps,
        )
    )

    return SmoothnessMetrics(
        sample_count=len(times),
        duration_seconds=duration,

        rms_velocity=_rms(
            velocity_magnitude
        ),
        peak_velocity=_peak(
            velocity_magnitude
        ),

        rms_acceleration=_rms(
            acceleration_magnitude
        ),
        peak_acceleration=_peak(
            acceleration_magnitude
        ),

        rms_jerk=_rms(
            jerk_magnitude
        ),
        peak_jerk=_peak(
            jerk_magnitude
        ),

        integrated_squared_jerk=
            integrated_squared_jerk,
    )


def calculate_derivatives(
    timestamps: ArrayLike,
    trajectory: ArrayLike,
) -> DerivativeSeries:
    """
    Calculate velocity, acceleration and jerk using the actual timestamps.

    np.gradient is used so the derivatives account for non-uniform sampling
    intervals.
    """

    times, positions = _validate_trajectory(
        timestamps,
        trajectory,
    )

    if len(times) < 4:
        raise ValueError(
            "At least 4 trajectory samples are required "
            "to calculate jerk."
        )

    velocity = np.gradient(
        positions,
        times,
        axis=0,
        edge_order=1,
    )

    acceleration = np.gradient(
        velocity,
        times,
        axis=0,
        edge_order=1,
    )

    jerk = np.gradient(
        acceleration,
        times,
        axis=0,
        edge_order=1,
    )

    return DerivativeSeries(
        timestamps=times.copy(),
        velocity=np.asarray(
            velocity,
            dtype=np.float64,
        ),
        acceleration=np.asarray(
            acceleration,
            dtype=np.float64,
        ),
        jerk=np.asarray(
            jerk,
            dtype=np.float64,
        ),
    )


# =====================================================================
# Per-axis / per-joint metrics
# =====================================================================

def rms_per_dimension(
    values: ArrayLike,
) -> FloatArray:
    """
    RMS value independently for every trajectory dimension.

    For an Nx7 joint trajectory this returns one value per Baxter joint.
    """

    array = _as_matrix(
        values,
        "values",
    )

    return np.sqrt(
        np.mean(
            np.square(array),
            axis=0,
        )
    )


def peak_per_dimension(
    values: ArrayLike,
) -> FloatArray:
    """
    Maximum absolute value independently for every trajectory dimension.
    """

    array = _as_matrix(
        values,
        "values",
    )

    return np.max(
        np.abs(array),
        axis=0,
    )


# =====================================================================
# Validation
# =====================================================================

def _validate_trajectory(
    timestamps: ArrayLike,
    trajectory: ArrayLike,
) -> tuple[FloatArray, FloatArray]:

    times = np.asarray(
        timestamps,
        dtype=np.float64,
    )

    positions = _as_matrix(
        trajectory,
        "trajectory",
    )

    if times.ndim != 1:
        raise ValueError(
            "timestamps must be a 1D array."
        )

    if len(times) != len(positions):
        raise ValueError(
            "timestamps and trajectory must contain "
            "the same number of samples."
        )

    if len(times) < 4:
        raise ValueError(
            "At least 4 samples are required."
        )

    if not np.all(
        np.isfinite(times)
    ):
        raise ValueError(
            "timestamps contain non-finite values."
        )

    time_steps = np.diff(
        times
    )

    if np.any(
        time_steps <= _EPSILON
    ):
        raise ValueError(
            "timestamps must be strictly increasing."
        )

    return (
        times,
        positions,
    )


def _as_matrix(
    value: ArrayLike,
    name: str,
) -> FloatArray:

    array = np.asarray(
        value,
        dtype=np.float64,
    )

    if array.ndim == 1:
        array = array[:, None]

    if array.ndim != 2:
        raise ValueError(
            f"{name} must be an NxD array."
        )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    return array


# =====================================================================
# Summary helpers
# =====================================================================

def _row_magnitude(
    values: FloatArray,
) -> FloatArray:

    return np.linalg.norm(
        values,
        axis=1,
    )


def _rms(
    values: FloatArray,
) -> float:

    if values.size == 0:
        return 0.0

    return float(
        np.sqrt(
            np.mean(
                np.square(values)
            )
        )
    )


def _peak(
    values: FloatArray,
) -> float:

    if values.size == 0:
        return 0.0

    return float(
        np.max(
            np.abs(values)
        )
    )