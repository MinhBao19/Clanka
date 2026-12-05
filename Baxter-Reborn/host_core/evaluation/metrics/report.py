from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from evaluation.metrics.pose import PoseMetrics


FloatArray = NDArray[np.float64]


# =====================================================================
# Generic statistical summary
# =====================================================================

@dataclass(frozen=True)
class MetricSummary:
    """
    Statistical summary of one scalar metric over an experiment.
    """

    count: int

    mean: float
    median: float
    rmse: float
    standard_deviation: float

    minimum: float
    maximum: float

    p90: float
    p95: float

    def as_dict(self) -> Dict[str, float | int]:
        return asdict(self)


# =====================================================================
# Pose report
# =====================================================================

@dataclass(frozen=True)
class PoseReport:
    """
    Experiment-level summary of frame-by-frame pose metrics.
    """

    elbow_position_error: MetricSummary
    wrist_position_error: MetricSummary
    mean_position_error: MetricSummary

    upper_arm_direction_error_deg: MetricSummary
    forearm_direction_error_deg: MetricSummary

    elbow_angle_error_deg: MetricSummary

    def as_dict(self) -> Dict[str, object]:
        return {
            "elbow_position_error":
                self.elbow_position_error.as_dict(),

            "wrist_position_error":
                self.wrist_position_error.as_dict(),

            "mean_position_error":
                self.mean_position_error.as_dict(),

            "upper_arm_direction_error_deg":
                self.upper_arm_direction_error_deg.as_dict(),

            "forearm_direction_error_deg":
                self.forearm_direction_error_deg.as_dict(),

            "elbow_angle_error_deg":
                self.elbow_angle_error_deg.as_dict(),
        }


# =====================================================================
# Generic summary function
# =====================================================================

def summarise_metric(
    values: ArrayLike,
) -> MetricSummary:
    """
    Calculate experiment-level statistics for one scalar metric.

    Non-finite values are ignored. This allows metrics that are undefined
    for some frames to be represented by NaN without invalidating the
    complete experiment.
    """

    array = np.asarray(
        values,
        dtype=np.float64,
    ).reshape(-1)

    array = array[
        np.isfinite(array)
    ]

    if array.size == 0:
        raise ValueError(
            "Cannot summarise a metric containing "
            "no finite values."
        )

    return MetricSummary(
        count=int(array.size),

        mean=float(
            np.mean(array)
        ),

        median=float(
            np.median(array)
        ),

        rmse=float(
            np.sqrt(
                np.mean(
                    np.square(array)
                )
            )
        ),

        standard_deviation=float(
            np.std(
                array,
                ddof=0,
            )
        ),

        minimum=float(
            np.min(array)
        ),

        maximum=float(
            np.max(array)
        ),

        p90=float(
            np.percentile(
                array,
                90.0,
            )
        ),

        p95=float(
            np.percentile(
                array,
                95.0,
            )
        ),
    )


# =====================================================================
# Pose aggregation
# =====================================================================

def build_pose_report(
    metrics: Iterable[PoseMetrics],
) -> PoseReport:
    """
    Aggregate frame-level PoseMetrics into an experiment-level report.
    """

    results = list(metrics)

    if not results:
        raise ValueError(
            "Cannot build a pose report without pose metrics."
        )

    return PoseReport(
        elbow_position_error=summarise_metric(
            [
                result.elbow_position_error
                for result in results
            ]
        ),

        wrist_position_error=summarise_metric(
            [
                result.wrist_position_error
                for result in results
            ]
        ),

        mean_position_error=summarise_metric(
            [
                result.mean_position_error
                for result in results
            ]
        ),

        upper_arm_direction_error_deg=summarise_metric(
            [
                result.upper_arm_direction_error_deg
                for result in results
            ]
        ),

        forearm_direction_error_deg=summarise_metric(
            [
                result.forearm_direction_error_deg
                for result in results
            ]
        ),

        elbow_angle_error_deg=summarise_metric(
            [
                result.elbow_angle_error_deg
                for result in results
            ]
        ),
    )


# =====================================================================
# Generic named-metric aggregation
# =====================================================================

def summarise_named_metrics(
    metrics: Mapping[str, ArrayLike],
) -> Dict[str, MetricSummary]:
    """
    Summarise an arbitrary collection of scalar metric sequences.

    Useful for adding future metrics without changing the reporting system.

    Example:

        {
            "wrist_error": [...],
            "orientation_error": [...],
            "custom_controller_metric": [...],
        }
    """

    return {
        name: summarise_metric(values)
        for name, values in metrics.items()
    }