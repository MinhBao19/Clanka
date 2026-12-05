from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


class MotionFeatureExtractor:
    """Extract temporal features from processed pose frames."""

    def extract(
        self,
        skeleton_sequence: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if len(skeleton_sequence) < 2:
            raise ValueError("At least two skeleton frames are required.")

        timestamps = np.asarray(
            [float(frame["timestamp"]) for frame in skeleton_sequence],
            dtype=np.float64,
        )
        positions = np.asarray(
            [
                frame["normalised_body_positions"]
                for frame in skeleton_sequence
            ],
            dtype=np.float64,
        )
        velocities = np.asarray(
            [
                frame["normalised_body_velocities"]
                for frame in skeleton_sequence
            ],
            dtype=np.float64,
        )
        valid = np.asarray(
            [frame["valid"] for frame in skeleton_sequence],
            dtype=bool,
        )

        self._validate(timestamps, positions, velocities, valid)

        accelerations = self._differentiate(velocities, timestamps)
        jerks = self._differentiate(accelerations, timestamps)

        pair_valid = valid[1:] & valid[:-1]
        segments = np.linalg.norm(np.diff(positions, axis=0), axis=2)
        segments[~pair_valid] = 0.0

        speed = np.linalg.norm(velocities, axis=2)
        acceleration = np.linalg.norm(accelerations, axis=2)
        jerk = np.linalg.norm(jerks, axis=2)

        return {
            "duration": float(timestamps[-1] - timestamps[0]),
            "frame_count": int(len(timestamps)),
            "joint_displacement": positions[-1] - positions[0],
            "joint_path_length": np.sum(segments, axis=0),
            "mean_joint_speed": self._masked_mean(speed, valid),
            "maximum_joint_speed": self._masked_max(speed, valid),
            "mean_joint_acceleration": self._masked_mean(
                acceleration, valid
            ),
            "maximum_joint_acceleration": self._masked_max(
                acceleration, valid
            ),
            "mean_joint_jerk": self._masked_mean(jerk, valid),
            "maximum_joint_jerk": self._masked_max(jerk, valid),
            "valid_frame_ratio": np.mean(valid, axis=0),
            "positions": positions,
            "velocities": velocities,
            "accelerations": accelerations,
            "jerk": jerks,
        }

    @staticmethod
    def _differentiate(
        values: np.ndarray,
        timestamps: np.ndarray,
    ) -> np.ndarray:
        output = np.zeros_like(values, dtype=np.float64)
        for index in range(1, len(values)):
            dt = timestamps[index] - timestamps[index - 1]
            if dt > 0.0:
                output[index] = (
                    values[index] - values[index - 1]
                ) / dt
        if len(values) > 1:
            output[0] = output[1]
        return output

    @staticmethod
    def _masked_mean(
        values: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        masked = np.where(valid, values, np.nan)
        return np.nan_to_num(np.nanmean(masked, axis=0))

    @staticmethod
    def _masked_max(
        values: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        masked = np.where(valid, values, np.nan)
        return np.nan_to_num(np.nanmax(masked, axis=0))

    @staticmethod
    def flatten(features: Dict[str, Any]) -> np.ndarray:
        vector: List[float] = [
            float(features["duration"]),
            float(features["frame_count"]),
        ]
        for key in [
            "joint_displacement",
            "joint_path_length",
            "mean_joint_speed",
            "maximum_joint_speed",
            "mean_joint_acceleration",
            "maximum_joint_acceleration",
            "mean_joint_jerk",
            "maximum_joint_jerk",
            "valid_frame_ratio",
        ]:
            vector.extend(
                np.asarray(features[key], dtype=np.float64)
                .reshape(-1)
                .tolist()
            )
        return np.asarray(vector, dtype=np.float64)

    @staticmethod
    def _validate(
        timestamps: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        if timestamps.ndim != 1:
            raise ValueError("timestamps must have shape (T,).")
        if np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("timestamps must be strictly increasing.")
        if positions.ndim != 3 or positions.shape[2] != 3:
            raise ValueError("positions must have shape (T, J, 3).")
        if velocities.shape != positions.shape:
            raise ValueError("velocities must match positions shape.")
        if valid.shape != positions.shape[:2]:
            raise ValueError("valid must have shape (T, J).")
