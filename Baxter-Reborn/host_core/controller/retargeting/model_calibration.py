from __future__ import annotations

import math
import time

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from controller.controller_config import ControllerConfig
from communication.robot_state_receiver import BaxterMeasuredState


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


# =====================================================================
# Data structures
# =====================================================================

@dataclass(frozen=True)
class CalibrationSample:
    sequence_id: int
    source_timestamp: float
    receive_timestamp: float
    joint_positions: FloatArray
    model_points: FloatArray
    measured_points: FloatArray
    frame_id: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "source_timestamp": self.source_timestamp,
            "receive_timestamp": self.receive_timestamp,
            "joint_positions": self.joint_positions.tolist(),
            "model_points": self.model_points.tolist(),
            "measured_points": self.measured_points.tolist(),
            "frame_id": self.frame_id,
        }


@dataclass(frozen=True)
class ModelCalibrationResult:
    accepted: bool
    mode: str
    rotation_matrix: FloatArray
    translation: FloatArray
    yaw_radians: float
    yaw_degrees: float
    sample_count: int
    point_count: int
    rms_error_metres: float
    maximum_error_metres: float
    mean_error_metres: float
    covariance_condition_number: float
    determinant: float
    message: str
    created_timestamp: float
    residual_vectors: FloatArray
    point_errors: FloatArray

    @property
    def homogeneous_transform(self) -> FloatArray:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation_matrix
        transform[:3, 3] = self.translation

        return transform

    def transform_points(self, points: ArrayLike) -> FloatArray:
        converted = _as_points(points, "points", minimum_count=1)

        return converted @ self.rotation_matrix.T + self.translation

    def transform_vector(self, vector: ArrayLike) -> FloatArray:
        converted = _as_vector(vector, "vector")

        return self.rotation_matrix @ converted

    def inverse_transform_points(self, points: ArrayLike) -> FloatArray:
        converted = _as_points(points, "points", minimum_count=1)

        return (converted - self.translation) @ self.rotation_matrix

    def as_dict(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted,
            "mode": self.mode,
            "rotation_matrix": self.rotation_matrix.tolist(),
            "translation": self.translation.tolist(),
            "yaw_radians": self.yaw_radians,
            "yaw_degrees": self.yaw_degrees,
            "sample_count": self.sample_count,
            "point_count": self.point_count,
            "rms_error_metres": self.rms_error_metres,
            "maximum_error_metres": self.maximum_error_metres,
            "mean_error_metres": self.mean_error_metres,
            "covariance_condition_number": self.covariance_condition_number,
            "determinant": self.determinant,
            "message": self.message,
            "created_timestamp": self.created_timestamp,
            "residual_vectors": self.residual_vectors.tolist(),
            "point_errors": self.point_errors.tolist(),
            "homogeneous_transform": self.homogeneous_transform.tolist(),
        }


# =====================================================================
# Calibration
# =====================================================================

class ModelCalibration:
    """
    Estimate model-to-measured robot-frame alignment.

    The transform is:

        p_measured = R @ p_model + t

    All thresholds and behaviour come from controller.yaml.
    """

    def __init__(self, config: ControllerConfig) -> None:
        self.config = config.model_calibration

        self._samples: List[CalibrationSample] = []
        self._result: Optional[ModelCalibrationResult] = None

        self.rejected_samples = 0
        self.duplicate_samples = 0
        self.insufficient_motion_samples = 0

        self.last_sample_error: Optional[str] = None

        self._validate_config()

    # =================================================================
    # State
    # =================================================================

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def can_estimate(self) -> bool:
        return self.sample_count >= self.config.minimum_samples

    @property
    def is_calibrated(self) -> bool:
        return self._result is not None and self._result.accepted

    @property
    def result(self) -> Optional[ModelCalibrationResult]:
        if self._result is None:
            return None

        return self._copy_result(self._result)

    @property
    def samples(self) -> Tuple[CalibrationSample, ...]:
        return tuple(self._copy_sample(sample) for sample in self._samples)

    # =================================================================
    # Lifecycle
    # =================================================================

    def reset(self) -> None:
        self._samples.clear()
        self._result = None

        self.rejected_samples = 0
        self.duplicate_samples = 0
        self.insufficient_motion_samples = 0
        self.last_sample_error = None

    # =================================================================
    # Sample collection
    # =================================================================

    def add_sample(self, measured_state: BaxterMeasuredState, model_points: ArrayLike) -> bool:
        """
        Add one measured/model correspondence.
        """

        if not self.config.enabled:
            return False

        try:
            sample = self._build_sample(measured_state, model_points)

            if self._is_duplicate_sample(sample):
                self.duplicate_samples += 1
                self.last_sample_error = f"Duplicate calibration sequence {sample.sequence_id}."
                return False

            if (
                self.config.require_motion_between_samples
                and self._samples
                and not self._has_sufficient_motion(self._samples[-1], sample)
            ):
                self.insufficient_motion_samples += 1
                self.last_sample_error = "Calibration sample did not move enough."
                return False

        except (TypeError, ValueError) as error:
            self.rejected_samples += 1
            self.last_sample_error = str(error)
            return False

        self._samples.append(sample)

        if len(self._samples) > self.config.maximum_samples:
            self._samples.pop(0)

        self._result = None
        self.last_sample_error = None

        return True

    # =================================================================
    # Estimation
    # =================================================================

    def estimate(self) -> ModelCalibrationResult:
        if not self.config.enabled:
            result = self._identity_result(
                accepted=True,
                message="Calibration disabled; using identity transform.",
            )

            self._result = result
            return self._copy_result(result)

        if not self.can_estimate:
            result = self._identity_result(
                accepted=False,
                message=(
                    f"Insufficient calibration samples: "
                    f"{self.sample_count} available, "
                    f"{self.config.minimum_samples} required."
                ),
            )

            self._result = result
            return self._copy_result(result)

        model_points, measured_points = self._combined_points()

        if self.config.mode == "yaw":
            rotation, translation, condition_number = self._estimate_yaw_transform(
                model_points,
                measured_points,
            )

        elif self.config.mode == "rigid":
            rotation, translation, condition_number = self._estimate_rigid_transform(
                model_points,
                measured_points,
            )

        else:
            raise RuntimeError(f"Unsupported calibration mode '{self.config.mode}'.")

        predicted = model_points @ rotation.T + translation
        residuals = measured_points - predicted
        point_errors = np.linalg.norm(residuals, axis=1)

        rms_error = float(np.sqrt(np.mean(point_errors * point_errors)))
        maximum_error = float(np.max(point_errors))
        mean_error = float(np.mean(point_errors))

        determinant = float(np.linalg.det(rotation))
        yaw = float(math.atan2(rotation[1, 0], rotation[0, 0]))

        reasons: List[str] = []

        if (
            not np.isfinite(condition_number)
            or condition_number > self.config.maximum_condition_number
        ):
            reasons.append(
                f"covariance condition number {condition_number:.6g} exceeds "
                f"{self.config.maximum_condition_number:.6g}"
            )

        if rms_error > self.config.maximum_rms_error_metres:
            reasons.append(
                f"RMS error {rms_error:.4f} m exceeds "
                f"{self.config.maximum_rms_error_metres:.4f} m"
            )

        if maximum_error > self.config.maximum_point_error_metres:
            reasons.append(
                f"maximum error {maximum_error:.4f} m exceeds "
                f"{self.config.maximum_point_error_metres:.4f} m"
            )

        if (
            self.config.reject_reflection
            and not np.isclose(determinant, 1.0, atol=1.0e-5)
        ):
            reasons.append(
                f"rotation determinant is {determinant:.6f}, expected +1"
            )

        accepted = not reasons

        if accepted:
            message = (
                f"Calibration accepted: yaw={math.degrees(yaw):+.2f} deg, "
                f"RMS={rms_error:.4f} m, maximum={maximum_error:.4f} m."
            )
        else:
            message = "Calibration rejected: " + "; ".join(reasons) + "."

        result = ModelCalibrationResult(
            accepted=accepted,
            mode=self.config.mode,
            rotation_matrix=rotation.copy(),
            translation=translation.copy(),
            yaw_radians=yaw,
            yaw_degrees=float(math.degrees(yaw)),
            sample_count=self.sample_count,
            point_count=int(model_points.shape[0]),
            rms_error_metres=rms_error,
            maximum_error_metres=maximum_error,
            mean_error_metres=mean_error,
            covariance_condition_number=float(condition_number),
            determinant=determinant,
            message=message,
            created_timestamp=time.time(),
            residual_vectors=residuals.copy(),
            point_errors=point_errors.copy(),
        )

        self._result = result

        return self._copy_result(result)

    # =================================================================
    # Transform helpers
    # =================================================================

    def transform_model_points(
        self,
        points: ArrayLike,
        require_calibrated: bool = True,
    ) -> FloatArray:
        result = self._result

        if result is None:
            if require_calibrated:
                raise RuntimeError("No model calibration result is available.")

            return _as_points(points, "points", minimum_count=1).copy()

        if require_calibrated and not result.accepted:
            raise RuntimeError(
                f"The current model calibration was not accepted: {result.message}"
            )

        return result.transform_points(points)

    def transform_model_vector(
        self,
        vector: ArrayLike,
        require_calibrated: bool = True,
    ) -> FloatArray:
        result = self._result

        if result is None:
            if require_calibrated:
                raise RuntimeError("No model calibration result is available.")

            return _as_vector(vector, "vector").copy()

        if require_calibrated and not result.accepted:
            raise RuntimeError(
                f"The current model calibration was not accepted: {result.message}"
            )

        return result.transform_vector(vector)

    # =================================================================
    # Sample construction
    # =================================================================

    def _build_sample(
        self,
        measured_state: BaxterMeasuredState,
        model_points: ArrayLike,
    ) -> CalibrationSample:
        if not isinstance(measured_state, BaxterMeasuredState):
            raise TypeError("measured_state must be a BaxterMeasuredState.")

        model = _as_points(model_points, "model_points", minimum_count=3)
        measured = np.asarray(measured_state.semantic_points, dtype=np.float64)

        if measured.ndim != 2 or measured.shape[1] != 3:
            raise ValueError(
                f"measured semantic points must have shape (N, 3), received {measured.shape}."
            )

        point_count = min(model.shape[0], measured.shape[0])

        if not self.config.use_hand_point:
            point_count = min(point_count, 3)

        if point_count < self.config.minimum_point_count:
            raise ValueError(
                f"Calibration requires at least {self.config.minimum_point_count} "
                f"corresponding points, received {point_count}."
            )

        model = model[:point_count].copy()
        measured = measured[:point_count].copy()

        if self.config.shoulder_relative:
            model -= model[0]
            measured -= measured[0]

        return CalibrationSample(
            sequence_id=int(measured_state.sequence_id),
            source_timestamp=float(measured_state.source_timestamp),
            receive_timestamp=float(measured_state.receive_timestamp),
            joint_positions=np.asarray(measured_state.joint_positions, dtype=np.float64).copy(),
            model_points=model,
            measured_points=measured,
            frame_id=str(measured_state.frame_id),
        )

    def _is_duplicate_sample(self, sample: CalibrationSample) -> bool:
        for existing in self._samples:
            if (
                existing.sequence_id == sample.sequence_id
                and np.isclose(
                    existing.source_timestamp,
                    sample.source_timestamp,
                    atol=1.0e-12,
                )
            ):
                return True

        return False

    def _has_sufficient_motion(
        self,
        previous: CalibrationSample,
        current: CalibrationSample,
    ) -> bool:
        count = min(
            previous.model_points.shape[0],
            current.model_points.shape[0],
        )

        difference = current.model_points[:count] - previous.model_points[:count]

        rms_motion = float(
            np.sqrt(
                np.mean(
                    np.sum(difference * difference, axis=1)
                )
            )
        )

        return rms_motion >= self.config.minimum_motion_metres

    # =================================================================
    # Combined correspondences
    # =================================================================

    def _combined_points(self) -> tuple[FloatArray, FloatArray]:
        model_points = []
        measured_points = []

        for sample in self._samples:
            model_points.append(sample.model_points)
            measured_points.append(sample.measured_points)

        return (
            np.concatenate(model_points, axis=0),
            np.concatenate(measured_points, axis=0),
        )

    # =================================================================
    # Yaw calibration
    # =================================================================

    def _estimate_yaw_transform(
        self,
        model_points: FloatArray,
        measured_points: FloatArray,
    ) -> tuple[FloatArray, FloatArray, float]:
        if self.config.estimate_translation:
            model_centroid = np.mean(model_points, axis=0)
            measured_centroid = np.mean(measured_points, axis=0)

            model_centered = model_points - model_centroid
            measured_centered = measured_points - measured_centroid
        else:
            model_centroid = np.zeros(3, dtype=np.float64)
            measured_centroid = np.zeros(3, dtype=np.float64)

            model_centered = model_points
            measured_centered = measured_points

        model_xy = model_centered[:, :2]
        measured_xy = measured_centered[:, :2]

        cross_term = np.sum(
            model_xy[:, 0] * measured_xy[:, 1]
            - model_xy[:, 1] * measured_xy[:, 0]
        )

        dot_term = np.sum(
            model_xy[:, 0] * measured_xy[:, 0]
            + model_xy[:, 1] * measured_xy[:, 1]
        )

        yaw = float(
            self.config.yaw_sign
            * math.atan2(cross_term, dot_term)
        )

        cosine = math.cos(yaw)
        sine = math.sin(yaw)

        rotation = np.asarray(
            [
                [cosine, -sine, 0.0],
                [sine, cosine, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        if self.config.estimate_translation:
            translation = measured_centroid - rotation @ model_centroid
        else:
            translation = np.zeros(3, dtype=np.float64)

        covariance = model_xy.T @ measured_xy

        singular_values = np.linalg.svd(
            covariance,
            compute_uv=False,
        )

        condition_number = self._condition_number(singular_values)

        return rotation, translation, condition_number

    # =================================================================
    # Full rigid calibration
    # =================================================================

    def _estimate_rigid_transform(
        self,
        model_points: FloatArray,
        measured_points: FloatArray,
    ) -> tuple[FloatArray, FloatArray, float]:
        if self.config.estimate_translation:
            model_centroid = np.mean(model_points, axis=0)
            measured_centroid = np.mean(measured_points, axis=0)

            model_centered = model_points - model_centroid
            measured_centered = measured_points - measured_centroid
        else:
            model_centroid = np.zeros(3, dtype=np.float64)
            measured_centroid = np.zeros(3, dtype=np.float64)

            model_centered = model_points
            measured_centered = measured_points

        covariance = model_centered.T @ measured_centered

        u, singular_values, vt = np.linalg.svd(covariance)

        rotation = vt.T @ u.T

        if np.linalg.det(rotation) < 0.0:
            vt[-1] *= -1.0
            rotation = vt.T @ u.T

        if self.config.estimate_translation:
            translation = measured_centroid - rotation @ model_centroid
        else:
            translation = np.zeros(3, dtype=np.float64)

        condition_number = self._condition_number(singular_values)

        return rotation, translation, condition_number

    # =================================================================
    # Identity result
    # =================================================================

    def _identity_result(
        self,
        accepted: bool,
        message: str,
    ) -> ModelCalibrationResult:
        return ModelCalibrationResult(
            accepted=accepted,
            mode=self.config.mode,
            rotation_matrix=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
            yaw_radians=0.0,
            yaw_degrees=0.0,
            sample_count=self.sample_count,
            point_count=0,
            rms_error_metres=0.0,
            maximum_error_metres=0.0,
            mean_error_metres=0.0,
            covariance_condition_number=1.0,
            determinant=1.0,
            message=message,
            created_timestamp=time.time(),
            residual_vectors=np.empty((0, 3), dtype=np.float64),
            point_errors=np.empty(0, dtype=np.float64),
        )

    # =================================================================
    # Validation
    # =================================================================

    def _validate_config(self) -> None:
        if self.config.mode not in {"yaw", "rigid"}:
            raise ValueError(
                "model_calibration.mode must be 'yaw' or 'rigid'."
            )

        if self.config.minimum_samples <= 0:
            raise ValueError(
                "model_calibration.minimum_samples must be positive."
            )

        if self.config.maximum_samples < self.config.minimum_samples:
            raise ValueError(
                "model_calibration.maximum_samples must be >= minimum_samples."
            )

        if self.config.minimum_point_count < 2:
            raise ValueError(
                "model_calibration.minimum_point_count must be >= 2."
            )

        if self.config.maximum_rms_error_metres <= 0.0:
            raise ValueError(
                "model_calibration.maximum_rms_error_metres must be positive."
            )

        if self.config.maximum_point_error_metres <= 0.0:
            raise ValueError(
                "model_calibration.maximum_point_error_metres must be positive."
            )

        if self.config.maximum_condition_number <= 0.0:
            raise ValueError(
                "model_calibration.maximum_condition_number must be positive."
            )

        if self.config.minimum_motion_metres <= 0.0:
            raise ValueError(
                "model_calibration.minimum_motion_metres must be positive."
            )

        if self.config.yaw_sign not in {-1.0, 1.0}:
            raise ValueError(
                "model_calibration.yaw_sign must be +1 or -1."
            )

    # =================================================================
    # Copy helpers
    # =================================================================

    @staticmethod
    def _copy_sample(sample: CalibrationSample) -> CalibrationSample:
        return CalibrationSample(
            sequence_id=sample.sequence_id,
            source_timestamp=sample.source_timestamp,
            receive_timestamp=sample.receive_timestamp,
            joint_positions=sample.joint_positions.copy(),
            model_points=sample.model_points.copy(),
            measured_points=sample.measured_points.copy(),
            frame_id=sample.frame_id,
        )

    @staticmethod
    def _copy_result(
        result: Optional[ModelCalibrationResult],
    ) -> Optional[ModelCalibrationResult]:
        if result is None:
            return None

        return ModelCalibrationResult(
            accepted=result.accepted,
            mode=result.mode,
            rotation_matrix=result.rotation_matrix.copy(),
            translation=result.translation.copy(),
            yaw_radians=result.yaw_radians,
            yaw_degrees=result.yaw_degrees,
            sample_count=result.sample_count,
            point_count=result.point_count,
            rms_error_metres=result.rms_error_metres,
            maximum_error_metres=result.maximum_error_metres,
            mean_error_metres=result.mean_error_metres,
            covariance_condition_number=result.covariance_condition_number,
            determinant=result.determinant,
            message=result.message,
            created_timestamp=result.created_timestamp,
            residual_vectors=result.residual_vectors.copy(),
            point_errors=result.point_errors.copy(),
        )

    # =================================================================
    # Numerical helpers
    # =================================================================

    @staticmethod
    def _condition_number(
        singular_values: FloatArray,
    ) -> float:
        values = np.asarray(
            singular_values,
            dtype=np.float64,
        )

        if values.size == 0:
            return float("inf")

        maximum = float(np.max(values))
        minimum = float(np.min(values))

        if maximum <= _EPSILON:
            return float("inf")

        if minimum <= _EPSILON:
            return float("inf")

        return maximum / minimum


# =====================================================================
# Validation helpers
# =====================================================================

def _as_points(
    value: ArrayLike,
    name: str,
    minimum_count: int,
) -> FloatArray:
    points = np.asarray(value, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"{name} must have shape (N, 3), received {points.shape}."
        )

    if points.shape[0] < minimum_count:
        raise ValueError(
            f"{name} must contain at least {minimum_count} points."
        )

    if not np.all(np.isfinite(points)):
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    return points.copy()


def _as_vector(
    value: ArrayLike,
    name: str,
) -> FloatArray:
    vector = np.asarray(value, dtype=np.float64)

    if vector.shape != (3,):
        raise ValueError(
            f"{name} must have shape (3,), received {vector.shape}."
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    return vector.copy()