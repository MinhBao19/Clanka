from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


# =====================================================================
# Result structures
# =====================================================================

@dataclass(frozen=True)
class MotionOnsetMetrics:
    """
    Human/reference and robot motion onset timing.

    Positive response_delay_seconds means the robot started after the
    reference motion.
    """

    reference_onset_time: Optional[float]
    robot_onset_time: Optional[float]
    response_delay_seconds: Optional[float]

    def as_dict(self) -> Dict[str, Optional[float]]:
        return {
            "reference_onset_time":
                self.reference_onset_time,

            "robot_onset_time":
                self.robot_onset_time,

            "response_delay_seconds":
                self.response_delay_seconds,
        }


@dataclass(frozen=True)
class TemporalLagMetrics:
    """
    Temporal lag estimated using normalized cross-correlation.

    Positive lag means the robot follows the reference.
    """

    lag_seconds: float
    correlation: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "lag_seconds":
                self.lag_seconds,

            "correlation":
                self.correlation,
        }


@dataclass(frozen=True)
class TimingMetrics:
    """
    Combined temporal-response metrics.
    """

    onset: MotionOnsetMetrics
    lag: TemporalLagMetrics

    def as_dict(self) -> Dict[str, object]:
        return {
            "onset": self.onset.as_dict(),
            "lag": self.lag.as_dict(),
        }


# =====================================================================
# Combined evaluation
# =====================================================================

def timing_metrics(
    reference_timestamps: ArrayLike,
    reference_trajectory: ArrayLike,
    robot_timestamps: ArrayLike,
    robot_trajectory: ArrayLike,
    resample_rate_hz: float = 30.0,
    maximum_lag_seconds: float = 2.0,
    onset_speed_threshold: float = 0.02,
    onset_minimum_duration_seconds: float = 0.10,
) -> TimingMetrics:
    """
    Evaluate temporal response between reference and robot trajectories.

    The trajectory may be any corresponding motion representation, for
    example:

        wrist position
        end-effector position
        joint-space trajectory

    For multi-dimensional trajectories, speed magnitude is used as the
    scalar signal for temporal comparison.
    """

    reference_times, reference = _validate_trajectory(
        reference_timestamps,
        reference_trajectory,
        "reference",
    )

    robot_times, robot = _validate_trajectory(
        robot_timestamps,
        robot_trajectory,
        "robot",
    )

    reference_speed_times, reference_speed = speed_profile(
        reference_times,
        reference,
    )

    robot_speed_times, robot_speed = speed_profile(
        robot_times,
        robot,
    )

    onset = motion_onset_metrics(
        reference_speed_times,
        reference_speed,
        robot_speed_times,
        robot_speed,
        speed_threshold=onset_speed_threshold,
        minimum_duration_seconds=
            onset_minimum_duration_seconds,
    )

    common_times, reference_resampled, robot_resampled = (
        resample_pair(
            reference_times,
            reference,
            robot_times,
            robot,
            sample_rate_hz=resample_rate_hz,
        )
    )

    _, reference_common_speed = speed_profile(
        common_times,
        reference_resampled,
    )

    _, robot_common_speed = speed_profile(
        common_times,
        robot_resampled,
    )

    lag = temporal_lag(
        reference_common_speed,
        robot_common_speed,
        sample_rate_hz=resample_rate_hz,
        maximum_lag_seconds=maximum_lag_seconds,
    )

    return TimingMetrics(
        onset=onset,
        lag=lag,
    )


# =====================================================================
# Speed
# =====================================================================

def speed_profile(
    timestamps: ArrayLike,
    trajectory: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """
    Calculate trajectory speed magnitude using actual timestamps.
    """

    times, positions = _validate_trajectory(
        timestamps,
        trajectory,
        "trajectory",
    )

    if len(times) < 2:
        raise ValueError(
            "At least two samples are required."
        )

    velocity = np.gradient(
        positions,
        times,
        axis=0,
        edge_order=1,
    )

    speed = np.linalg.norm(
        velocity,
        axis=1,
    )

    return (
        times.copy(),
        speed.astype(np.float64),
    )


# =====================================================================
# Motion onset
# =====================================================================

def motion_onset_metrics(
    reference_timestamps: ArrayLike,
    reference_speed: ArrayLike,
    robot_timestamps: ArrayLike,
    robot_speed: ArrayLike,
    speed_threshold: float,
    minimum_duration_seconds: float,
) -> MotionOnsetMetrics:
    """
    Compare the start of sustained motion.
    """

    reference_onset = detect_motion_onset(
        reference_timestamps,
        reference_speed,
        speed_threshold,
        minimum_duration_seconds,
    )

    robot_onset = detect_motion_onset(
        robot_timestamps,
        robot_speed,
        speed_threshold,
        minimum_duration_seconds,
    )

    if (
        reference_onset is None
        or robot_onset is None
    ):
        delay = None

    else:
        delay = float(
            robot_onset
            - reference_onset
        )

    return MotionOnsetMetrics(
        reference_onset_time=
            reference_onset,

        robot_onset_time=
            robot_onset,

        response_delay_seconds=
            delay,
    )


def detect_motion_onset(
    timestamps: ArrayLike,
    speed: ArrayLike,
    speed_threshold: float,
    minimum_duration_seconds: float,
) -> Optional[float]:
    """
    Detect the first sustained interval above the speed threshold.
    """

    times = _as_timestamps(
        timestamps,
        "timestamps",
    )

    values = np.asarray(
        speed,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            "speed must be a 1D array."
        )

    if len(times) != len(values):
        raise ValueError(
            "timestamps and speed must have equal length."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "speed contains non-finite values."
        )

    if speed_threshold < 0.0:
        raise ValueError(
            "speed_threshold must be non-negative."
        )

    if minimum_duration_seconds <= 0.0:
        raise ValueError(
            "minimum_duration_seconds must be positive."
        )

    moving = (
        values >= speed_threshold
    )

    start_index = None

    for index, is_moving in enumerate(moving):

        if is_moving:

            if start_index is None:
                start_index = index

            duration = (
                times[index]
                - times[start_index]
            )

            if (
                duration
                >= minimum_duration_seconds
            ):
                return float(
                    times[start_index]
                )

        else:
            start_index = None

    return None


# =====================================================================
# Temporal resampling
# =====================================================================

def resample_pair(
    reference_timestamps: ArrayLike,
    reference_trajectory: ArrayLike,
    robot_timestamps: ArrayLike,
    robot_trajectory: ArrayLike,
    sample_rate_hz: float,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """
    Resample reference and robot trajectories onto a common timeline.

    Only their overlapping time interval is used.
    """

    if (
        not np.isfinite(sample_rate_hz)
        or sample_rate_hz <= 0.0
    ):
        raise ValueError(
            "sample_rate_hz must be positive and finite."
        )

    reference_times, reference = _validate_trajectory(
        reference_timestamps,
        reference_trajectory,
        "reference",
    )

    robot_times, robot = _validate_trajectory(
        robot_timestamps,
        robot_trajectory,
        "robot",
    )

    if reference.shape[1] != robot.shape[1]:
        raise ValueError(
            "Reference and robot trajectories must "
            "have the same dimensionality."
        )

    start = max(
        float(reference_times[0]),
        float(robot_times[0]),
    )

    end = min(
        float(reference_times[-1]),
        float(robot_times[-1]),
    )

    if end <= start:
        raise ValueError(
            "Reference and robot trajectories do not "
            "overlap in time."
        )

    period = (
        1.0
        / sample_rate_hz
    )

    sample_count = int(
        np.floor(
            (end - start)
            / period
        )
    ) + 1

    if sample_count < 2:
        raise ValueError(
            "Overlapping interval is too short."
        )

    common_times = (
        start
        + np.arange(
            sample_count,
            dtype=np.float64,
        ) * period
    )

    reference_resampled = interpolate_trajectory(
        reference_times,
        reference,
        common_times,
    )

    robot_resampled = interpolate_trajectory(
        robot_times,
        robot,
        common_times,
    )

    return (
        common_times,
        reference_resampled,
        robot_resampled,
    )


def interpolate_trajectory(
    timestamps: ArrayLike,
    trajectory: ArrayLike,
    target_timestamps: ArrayLike,
) -> FloatArray:
    """
    Linear interpolation of an NxD trajectory.
    """

    times, positions = _validate_trajectory(
        timestamps,
        trajectory,
        "trajectory",
    )

    targets = _as_timestamps(
        target_timestamps,
        "target_timestamps",
    )

    if (
        targets[0] < times[0]
        or targets[-1] > times[-1]
    ):
        raise ValueError(
            "target_timestamps must lie inside "
            "the trajectory time range."
        )

    output = np.empty(
        (
            len(targets),
            positions.shape[1],
        ),
        dtype=np.float64,
    )

    for dimension in range(
        positions.shape[1]
    ):
        output[:, dimension] = np.interp(
            targets,
            times,
            positions[:, dimension],
        )

    return output


# =====================================================================
# Cross-correlation lag
# =====================================================================

def temporal_lag(
    reference_signal: ArrayLike,
    robot_signal: ArrayLike,
    sample_rate_hz: float,
    maximum_lag_seconds: float,
) -> TemporalLagMetrics:
    """
    Estimate robot lag using normalized cross-correlation.

    Positive lag:
        robot follows reference

    Negative lag:
        robot leads reference
    """

    reference = _as_signal(
        reference_signal,
        "reference_signal",
    )

    robot = _as_signal(
        robot_signal,
        "robot_signal",
    )

    if len(reference) != len(robot):
        raise ValueError(
            "Signals must have equal length."
        )

    if len(reference) < 2:
        raise ValueError(
            "At least two samples are required."
        )

    if sample_rate_hz <= 0.0:
        raise ValueError(
            "sample_rate_hz must be positive."
        )

    if maximum_lag_seconds < 0.0:
        raise ValueError(
            "maximum_lag_seconds cannot be negative."
        )

    reference = (
        reference
        - np.mean(reference)
    )

    robot = (
        robot
        - np.mean(robot)
    )

    maximum_lag_samples = int(
        round(
            maximum_lag_seconds
            * sample_rate_hz
        )
    )

    best_lag = 0
    best_correlation = -np.inf

    for lag in range(
        -maximum_lag_samples,
        maximum_lag_samples + 1,
    ):

        if lag > 0:

            reference_slice = (
                reference[:-lag]
            )

            robot_slice = (
                robot[lag:]
            )

        elif lag < 0:

            offset = abs(lag)

            reference_slice = (
                reference[offset:]
            )

            robot_slice = (
                robot[:-offset]
            )

        else:

            reference_slice = reference
            robot_slice = robot

        if len(reference_slice) < 2:
            continue

        denominator = float(
            np.linalg.norm(
                reference_slice
            )
            * np.linalg.norm(
                robot_slice
            )
        )

        if denominator <= _EPSILON:
            continue

        correlation = float(
            np.dot(
                reference_slice,
                robot_slice,
            )
            / denominator
        )

        if correlation > best_correlation:

            best_correlation = correlation
            best_lag = lag

    if not np.isfinite(
        best_correlation
    ):
        raise ValueError(
            "Unable to calculate temporal lag. "
            "The signals may contain insufficient motion."
        )

    return TemporalLagMetrics(
        lag_seconds=float(
            best_lag
            / sample_rate_hz
        ),
        correlation=float(
            best_correlation
        ),
    )


# =====================================================================
# Validation
# =====================================================================

def _validate_trajectory(
    timestamps: ArrayLike,
    trajectory: ArrayLike,
    name: str,
) -> tuple[FloatArray, FloatArray]:

    times = _as_timestamps(
        timestamps,
        f"{name}_timestamps",
    )

    positions = np.asarray(
        trajectory,
        dtype=np.float64,
    )

    if positions.ndim == 1:
        positions = positions[:, None]

    if positions.ndim != 2:
        raise ValueError(
            f"{name}_trajectory must be NxD."
        )

    if len(times) != len(positions):
        raise ValueError(
            f"{name} timestamps and trajectory "
            "must have equal length."
        )

    if len(times) < 2:
        raise ValueError(
            f"{name} requires at least two samples."
        )

    if not np.all(
        np.isfinite(positions)
    ):
        raise ValueError(
            f"{name}_trajectory contains "
            "non-finite values."
        )

    return (
        times,
        positions,
    )


def _as_timestamps(
    value: ArrayLike,
    name: str,
) -> FloatArray:

    array = np.asarray(
        value,
        dtype=np.float64,
    )

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be a 1D array."
        )

    if len(array) == 0:
        raise ValueError(
            f"{name} cannot be empty."
        )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    if np.any(
        np.diff(array) <= 0.0
    ):
        raise ValueError(
            f"{name} must be strictly increasing."
        )

    return array


def _as_signal(
    value: ArrayLike,
    name: str,
) -> FloatArray:

    array = np.asarray(
        value,
        dtype=np.float64,
    )

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be a 1D array."
        )

    if not np.all(
        np.isfinite(array)
    ):
        raise ValueError(
            f"{name} contains non-finite values."
        )

    return array