from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from controller.controller_config import ControllerConfig


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-9


# =====================================================================
# Input and output structures
# =====================================================================

@dataclass(frozen=True)
class HumanArmInput:
    """
    Human shoulder, elbow, and wrist landmarks before controller-side
    preprocessing.

    The input points must already be expressed in the controller-ready
    human coordinate frame supplied by perception.

    No camera-frame or body-frame rotation is performed here.
    """

    shoulder: ArrayLike
    elbow: ArrayLike
    wrist: ArrayLike

    shoulder_confidence: float
    elbow_confidence: float
    wrist_confidence: float

    timestamp: Optional[float]
    sequence_id: Optional[int]


@dataclass(frozen=True)
class ProcessedHumanArm:
    """
    Processed shoulder-relative human arm.

    points:
        Shape (3, 3), ordered:

            shoulder
            elbow
            wrist

    The shoulder is always approximately:

        [0.0, 0.0, 0.0]
    """

    limb: str

    points: FloatArray

    shoulder: FloatArray
    elbow: FloatArray
    wrist: FloatArray

    original_upper_arm_length: float
    original_forearm_length: float
    original_total_length: float

    processed_upper_arm_length: float
    processed_forearm_length: float
    processed_total_length: float

    scale_factor: float
    confidence: float

    raw_points: FloatArray
    shoulder_relative_points: FloatArray
    scaled_points: FloatArray
    smoothed_points: FloatArray

    timestamp: Optional[float]
    sequence_id: Optional[int]


# =====================================================================
# Human arm preprocessor
# =====================================================================

class HumanArmPreprocessor:
    """
    Prepare one human arm for robot retargeting.

    One instance represents one limb.

    Separate instances should be created for:

        left
        right

    This keeps temporal smoothing independent between the two arms.

    Responsibilities:

        validation
        shoulder-relative conversion
        scaling
        temporal smoothing

    Coordinate transformation is deliberately NOT performed here.

    The perception pipeline is responsible for producing the canonical
    controller-ready human frame before packets reach this module.
    """

    def __init__(
        self,
        config: ControllerConfig,
        limb: str,
    ) -> None:
        self.controller_config = config
        self.config = config.human_arm_preprocessor

        self.limb = self._validate_limb(
            limb
        )

        self._previous_points: Optional[FloatArray] = None

        self._validate_config()

    # =================================================================
    # Limb
    # =================================================================

    def _validate_limb(
        self,
        limb: str,
    ) -> str:
        limb = str(
            limb
        ).strip().lower()

        if limb not in self.controller_config.controlled_limbs:
            raise ValueError(
                "Limb '{}' is not enabled. Enabled limbs: {}.".format(
                    limb,
                    ", ".join(
                        self.controller_config.controlled_limbs
                    ),
                )
            )

        return limb

    # =================================================================
    # Public interface
    # =================================================================

    def reset(
        self,
    ) -> None:
        """
        Clear temporal smoothing state for this limb.
        """

        self._previous_points = None

    def process(
        self,
        arm: HumanArmInput,
    ) -> ProcessedHumanArm:
        """
        Validate, make shoulder-relative, scale, and smooth one human arm.
        """

        if not isinstance(
            arm,
            HumanArmInput,
        ):
            raise TypeError(
                "arm must be a HumanArmInput."
            )

        shoulder = self._as_point(
            arm.shoulder,
            "shoulder",
        )

        elbow = self._as_point(
            arm.elbow,
            "elbow",
        )

        wrist = self._as_point(
            arm.wrist,
            "wrist",
        )

        confidence = self._validate_confidences(
            arm.shoulder_confidence,
            arm.elbow_confidence,
            arm.wrist_confidence,
        )

        raw_points = np.stack(
            (
                shoulder,
                elbow,
                wrist,
            ),
            axis=0,
        )

        upper_arm_vector = (
            elbow
            - shoulder
        )

        forearm_vector = (
            wrist
            - elbow
        )

        upper_arm_length = float(
            np.linalg.norm(
                upper_arm_vector
            )
        )

        forearm_length = float(
            np.linalg.norm(
                forearm_vector
            )
        )

        self._validate_segment_length(
            upper_arm_length,
            "upper arm",
        )

        self._validate_segment_length(
            forearm_length,
            "forearm",
        )

        total_length = (
            upper_arm_length
            + forearm_length
        )

        shoulder_relative_points = (
            raw_points
            - shoulder
        )

        scale_factor = self._calculate_scale_factor(
            total_length
        )

        scaled_points = (
            shoulder_relative_points
            * scale_factor
        )

        smoothed_points = self._smooth_points(
            scaled_points
        )

        points = (
            smoothed_points
            - smoothed_points[0]
        )

        processed_upper_arm_length = float(
            np.linalg.norm(
                points[1]
                - points[0]
            )
        )

        processed_forearm_length = float(
            np.linalg.norm(
                points[2]
                - points[1]
            )
        )

        processed_total_length = (
            processed_upper_arm_length
            + processed_forearm_length
        )

        return ProcessedHumanArm(
            limb=self.limb,

            points=points.copy(),

            shoulder=points[0].copy(),
            elbow=points[1].copy(),
            wrist=points[2].copy(),

            original_upper_arm_length=upper_arm_length,
            original_forearm_length=forearm_length,
            original_total_length=total_length,

            processed_upper_arm_length=processed_upper_arm_length,
            processed_forearm_length=processed_forearm_length,
            processed_total_length=processed_total_length,

            scale_factor=scale_factor,
            confidence=confidence,

            raw_points=raw_points.copy(),
            shoulder_relative_points=shoulder_relative_points.copy(),
            scaled_points=scaled_points.copy(),
            smoothed_points=smoothed_points.copy(),

            timestamp=self._optional_float(
                arm.timestamp,
                "timestamp",
            ),

            sequence_id=self._optional_integer(
                arm.sequence_id,
                "sequence_id",
            ),
        )

    def process_points(
        self,
        shoulder: ArrayLike,
        elbow: ArrayLike,
        wrist: ArrayLike,
        shoulder_confidence: float,
        elbow_confidence: float,
        wrist_confidence: float,
        timestamp: Optional[float],
        sequence_id: Optional[int],
    ) -> ProcessedHumanArm:
        """
        Convenience wrapper for processing three landmarks directly.
        """

        return self.process(
            HumanArmInput(
                shoulder=shoulder,
                elbow=elbow,
                wrist=wrist,

                shoulder_confidence=shoulder_confidence,
                elbow_confidence=elbow_confidence,
                wrist_confidence=wrist_confidence,

                timestamp=timestamp,
                sequence_id=sequence_id,
            )
        )

    # =================================================================
    # Scaling
    # =================================================================

    def _calculate_scale_factor(
        self,
        human_total_length: float,
    ) -> float:
        """
        Calculate human-to-robot arm scale.
        """

        if self.config.scale_mode == "none":
            return 1.0

        if human_total_length <= _EPSILON:
            raise ValueError(
                "Human arm length is too small to scale."
            )

        return float(
            self.config.robot_arm_length_metres
            / human_total_length
        )

    # =================================================================
    # Temporal smoothing
    # =================================================================

    def _smooth_points(
        self,
        points: FloatArray,
    ) -> FloatArray:
        """
        Apply exponential smoothing for this limb only.
        """

        alpha = self.config.smoothing_alpha

        if (
            alpha >= 1.0
            or self._previous_points is None
        ):
            filtered = points.copy()

        else:
            filtered = (
                alpha * points
                + (1.0 - alpha)
                * self._previous_points
            )

        self._previous_points = (
            filtered.copy()
        )

        return filtered

    # =================================================================
    # Configuration validation
    # =================================================================

    def _validate_config(
        self,
    ) -> None:
        if self.config.robot_arm_length_metres <= 0.0:
            raise ValueError(
                "human_arm_preprocessor.robot_arm_length_metres "
                "must be positive."
            )

        if self.config.minimum_segment_length_metres <= 0.0:
            raise ValueError(
                "human_arm_preprocessor.minimum_segment_length_metres "
                "must be positive."
            )

        if not (
            0.0
            <= self.config.minimum_confidence
            <= 1.0
        ):
            raise ValueError(
                "human_arm_preprocessor.minimum_confidence "
                "must be in [0, 1]."
            )

        if self.config.scale_mode not in {
            "total_length",
            "none",
        }:
            raise ValueError(
                "human_arm_preprocessor.scale_mode must be "
                "'total_length' or 'none'."
            )

        if not (
            0.0
            < self.config.smoothing_alpha
            <= 1.0
        ):
            raise ValueError(
                "human_arm_preprocessor.smoothing_alpha "
                "must be in (0, 1]."
            )

    # =================================================================
    # Landmark validation
    # =================================================================

    def _validate_confidences(
        self,
        shoulder_confidence: float,
        elbow_confidence: float,
        wrist_confidence: float,
    ) -> float:
        confidences = np.asarray(
            [
                shoulder_confidence,
                elbow_confidence,
                wrist_confidence,
            ],
            dtype=np.float64,
        )

        if not np.all(
            np.isfinite(
                confidences
            )
        ):
            raise ValueError(
                "Human landmark confidences must be finite."
            )

        if (
            np.any(
                confidences < 0.0
            )
            or np.any(
                confidences > 1.0
            )
        ):
            raise ValueError(
                "Human landmark confidences must be in [0, 1]."
            )

        minimum_confidence = float(
            np.min(
                confidences
            )
        )

        if (
            minimum_confidence
            < self.config.minimum_confidence
        ):
            raise ValueError(
                "Human {} arm confidence {:.3f} is below "
                "configured minimum {:.3f}.".format(
                    self.limb,
                    minimum_confidence,
                    self.config.minimum_confidence,
                )
            )

        return minimum_confidence

    def _validate_segment_length(
        self,
        length: float,
        segment_name: str,
    ) -> None:
        if not np.isfinite(
            length
        ):
            raise ValueError(
                "{} length must be finite.".format(
                    segment_name
                )
            )

        if (
            length
            < self.config.minimum_segment_length_metres
        ):
            raise ValueError(
                "{} {} length {:.6f} m is below configured "
                "minimum {:.6f} m.".format(
                    self.limb,
                    segment_name,
                    length,
                    self.config.minimum_segment_length_metres,
                )
            )

    # =================================================================
    # Conversion helpers
    # =================================================================

    @staticmethod
    def _as_point(
        value: ArrayLike,
        name: str,
    ) -> FloatArray:
        point = np.asarray(
            value,
            dtype=np.float64,
        )

        if point.shape != (
            3,
        ):
            raise ValueError(
                "{} must have shape (3,), received {}.".format(
                    name,
                    point.shape,
                )
            )

        if not np.all(
            np.isfinite(
                point
            )
        ):
            raise ValueError(
                "{} contains NaN or infinite values.".format(
                    name
                )
            )

        return point.copy()

    @staticmethod
    def _optional_float(
        value: Optional[float],
        name: str,
    ) -> Optional[float]:
        if value is None:
            return None

        converted = float(
            value
        )

        if not np.isfinite(
            converted
        ):
            raise ValueError(
                "{} must be finite.".format(
                    name
                )
            )

        return converted

    @staticmethod
    def _optional_integer(
        value: Optional[int],
        name: str,
    ) -> Optional[int]:
        if value is None:
            return None

        if isinstance(
            value,
            bool,
        ):
            raise ValueError(
                "{} must be an integer, not bool.".format(
                    name
                )
            )

        converted = int(
            value
        )

        if (
            float(
                converted
            )
            != float(
                value
            )
        ):
            raise ValueError(
                "{} must contain an integer value.".format(
                    name
                )
            )

        return converted


# =====================================================================
# Packet landmark extraction
# =====================================================================

def extract_arm_from_landmarks(
    landmarks: Union[
        Mapping[str, object],
        Sequence[ArrayLike],
    ],
    side: str,
    timestamp: Optional[float] = None,
    sequence_id: Optional[int] = None,
) -> HumanArmInput:
    """
    Construct HumanArmInput from a controller pose packet.

    Named packet format:

        landmarks = {
            "left_shoulder": {
                "position": [...],
                "confidence": 0.95,
                "valid": true,
            },

            "right_shoulder": {
                "position": [...],
                "confidence": 0.95,
                "valid": true,
            },

            ...
        }

    The selected side may be either:

        left
        right
    """

    limb = str(
        side
    ).strip().lower()

    if limb not in {
        "left",
        "right",
    }:
        raise ValueError(
            "side must be 'left' or 'right'."
        )

    if isinstance(
        landmarks,
        Mapping,
    ):
        shoulder_name = (
            "{}_shoulder".format(
                limb
            )
        )

        elbow_name = (
            "{}_elbow".format(
                limb
            )
        )

        wrist_name = (
            "{}_wrist".format(
                limb
            )
        )

        shoulder = _extract_named_landmark(
            landmarks,
            shoulder_name,
        )

        elbow = _extract_named_landmark(
            landmarks,
            elbow_name,
        )

        wrist = _extract_named_landmark(
            landmarks,
            wrist_name,
        )

        return HumanArmInput(
            shoulder=shoulder["position"],
            elbow=elbow["position"],
            wrist=wrist["position"],

            shoulder_confidence=shoulder["confidence"],
            elbow_confidence=elbow["confidence"],
            wrist_confidence=wrist["confidence"],

            timestamp=timestamp,
            sequence_id=sequence_id,
        )

    points = list(
        landmarks
    )

    if len(
        points
    ) != 3:
        raise ValueError(
            "Ordered landmarks must contain exactly "
            "shoulder, elbow, and wrist."
        )

    return HumanArmInput(
        shoulder=points[0],
        elbow=points[1],
        wrist=points[2],

        shoulder_confidence=1.0,
        elbow_confidence=1.0,
        wrist_confidence=1.0,

        timestamp=timestamp,
        sequence_id=sequence_id,
    )


def _extract_named_landmark(
    landmarks: Mapping[str, object],
    name: str,
) -> dict:
    if name not in landmarks:
        raise ValueError(
            "Missing required landmark '{}'.".format(
                name
            )
        )

    landmark = landmarks[name]

    if not isinstance(
        landmark,
        Mapping,
    ):
        raise ValueError(
            "Landmark '{}' must be a mapping.".format(
                name
            )
        )

    if "position" not in landmark:
        raise ValueError(
            "Landmark '{}' is missing position.".format(
                name
            )
        )

    if "confidence" not in landmark:
        raise ValueError(
            "Landmark '{}' is missing confidence.".format(
                name
            )
        )

    if "valid" not in landmark:
        raise ValueError(
            "Landmark '{}' is missing valid state.".format(
                name
            )
        )

    if not isinstance(
        landmark["valid"],
        bool,
    ):
        raise ValueError(
            "Landmark '{}'.valid must be bool.".format(
                name
            )
        )

    if not landmark["valid"]:
        raise ValueError(
            "Landmark '{}' is marked invalid.".format(
                name
            )
        )

    position = np.asarray(
        landmark["position"],
        dtype=np.float64,
    )

    if position.shape != (
        3,
    ):
        raise ValueError(
            "Landmark '{}'.position must have shape (3,), "
            "received {}.".format(
                name,
                position.shape,
            )
        )

    if not np.all(
        np.isfinite(
            position
        )
    ):
        raise ValueError(
            "Landmark '{}'.position contains "
            "non-finite values.".format(
                name
            )
        )

    confidence = float(
        landmark["confidence"]
    )

    if not np.isfinite(
        confidence
    ):
        raise ValueError(
            "Landmark '{}'.confidence must be finite.".format(
                name
            )
        )

    if not (
        0.0
        <= confidence
        <= 1.0
    ):
        raise ValueError(
            "Landmark '{}'.confidence must be in [0, 1]."
            .format(
                name
            )
        )

    return {
        "position": position.copy(),
        "confidence": confidence,
        "valid": True,
    }