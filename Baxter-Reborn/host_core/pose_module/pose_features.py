from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from shared.constants import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from shared.math_utils import angle_between, distance


class PoseFeatureExtractor:
    """Extract per-frame geometric and kinematic pose features."""

    def extract(self, skeleton: Dict[str, Any]) -> Dict[str, Any]:
        body = np.asarray(
            skeleton["normalised_body_positions"],
            dtype=np.float64,
        )
        velocity = np.asarray(
            skeleton["normalised_body_velocities"],
            dtype=np.float64,
        )
        confidence = np.asarray(
            skeleton["confidence"],
            dtype=np.float64,
        )
        valid = np.asarray(skeleton["valid"], dtype=bool)

        valid_positions = body[valid]
        if len(valid_positions) == 0:
            centre = np.zeros(3, dtype=np.float64)
            body_height = 0.0
        else:
            centre = np.mean(valid_positions, axis=0)
            body_height = float(
                np.max(valid_positions[:, 2])
                - np.min(valid_positions[:, 2])
            )

        return {
            "joint_angles": self._joint_angles(body, valid),
            "joint_speed": np.linalg.norm(velocity, axis=1),
            "centre_of_visible_joints": centre,
            "body_height": body_height,
            "arm_span": self._safe_distance(
                body,
                valid,
                LEFT_WRIST,
                RIGHT_WRIST,
            ),
            "confidence_mean": float(np.mean(confidence)),
            "confidence_min": float(np.min(confidence)),
            "valid_joint_ratio": float(np.mean(valid)),
        }

    def _joint_angles(
        self,
        body: np.ndarray,
        valid: np.ndarray,
    ) -> Dict[str, float]:
        return {
            "left_elbow": self._safe_angle(
                body, valid, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST
            ),
            "right_elbow": self._safe_angle(
                body, valid, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
            ),
            "left_knee": self._safe_angle(
                body, valid, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE
            ),
            "right_knee": self._safe_angle(
                body, valid, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE
            ),
        }

    @staticmethod
    def _safe_angle(
        body: np.ndarray,
        valid: np.ndarray,
        a: int,
        b: int,
        c: int,
    ) -> float:
        if not (valid[a] and valid[b] and valid[c]):
            return float("nan")
        try:
            return float(
                angle_between(body[a] - body[b], body[c] - body[b])
            )
        except ValueError:
            return float("nan")

    @staticmethod
    def _safe_distance(
        body: np.ndarray,
        valid: np.ndarray,
        a: int,
        b: int,
    ) -> float:
        if not (valid[a] and valid[b]):
            return float("nan")
        return float(distance(body[a], body[b]))

    @staticmethod
    def flatten(features: Dict[str, Any]) -> np.ndarray:
        vector: List[float] = []
        vector.extend(
            float(value)
            for value in features["joint_angles"].values()
        )
        vector.extend(
            np.asarray(features["joint_speed"]).reshape(-1).tolist()
        )
        vector.extend(
            np.asarray(
                features["centre_of_visible_joints"]
            ).reshape(-1).tolist()
        )
        vector.extend(
            [
                float(features["body_height"]),
                float(features["arm_span"]),
                float(features["confidence_mean"]),
                float(features["confidence_min"]),
                float(features["valid_joint_ratio"]),
            ]
        )
        return np.asarray(vector, dtype=np.float64)
