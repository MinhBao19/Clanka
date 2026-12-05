from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from shared.constants import NUM_LANDMARKS


class SkeletonFilter:
    """Filter pose landmarks and calculate world-frame velocities."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.invalid_hold_seconds = float(self.config["invalid_hold_seconds"])
        self.alpha_high = float(self.config["alpha_high"])
        self.alpha_low = float(self.config["alpha_low"])
        self.high_confidence = float(self.config["high_confidence"])
        self.minimum_confidence = float(self.config["minimum_confidence"])
        self.held_confidence_decay_per_second = float(self.config["held_confidence_decay_per_second"])

        self._validate_config()
        self.reset()

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Perception configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        if "skeleton_filter" not in config:
            raise KeyError("Missing required configuration section: skeleton_filter")

        section = config["skeleton_filter"]

        if not isinstance(section, dict):
            raise ValueError("skeleton_filter must be a YAML mapping.")

        required = [
            "enabled",
            "invalid_hold_seconds",
            "alpha_high",
            "alpha_low",
            "high_confidence",
            "minimum_confidence",
            "held_confidence_decay_per_second",
        ]

        for key in required:
            if key not in section:
                raise KeyError(f"Missing required configuration setting: skeleton_filter.{key}")

        return section

    def _validate_config(self) -> None:
        for name in ("alpha_high", "alpha_low", "high_confidence", "minimum_confidence"):
            value = float(self.config[name])

            if not 0.0 <= value <= 1.0:
                raise ValueError(f"skeleton_filter.{name} must be between 0 and 1.")

        if self.invalid_hold_seconds < 0.0:
            raise ValueError("skeleton_filter.invalid_hold_seconds must be >= 0.")
        if self.held_confidence_decay_per_second < 0.0:
            raise ValueError("skeleton_filter.held_confidence_decay_per_second must be >= 0.")

    def process(self, skeleton: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if skeleton is None:
            return None

        timestamp = float(skeleton["timestamp"])
        image_positions = np.asarray(skeleton["image_positions"], dtype=np.float32)
        world_positions = np.asarray(skeleton["world_positions"], dtype=np.float32)
        confidence = np.asarray(skeleton["confidence"], dtype=np.float32)

        self._validate_inputs(image_positions, world_positions, confidence)

        finite_image = np.all(np.isfinite(image_positions), axis=1)
        finite_world = np.all(np.isfinite(world_positions), axis=1)
        measured_valid = finite_image & finite_world & np.isfinite(confidence) & (confidence >= self.minimum_confidence)

        if not self.enabled:
            result = dict(skeleton)
            result["image_positions"] = np.nan_to_num(image_positions)
            result["world_positions"] = np.nan_to_num(world_positions)
            result["world_velocities"] = self._calculate_velocity(world_positions, measured_valid, timestamp)
            result["velocities"] = result["world_velocities"]
            result["measured_valid"] = measured_valid
            result["valid"] = measured_valid
            result["controller_confidence"] = confidence.copy()
            result["held_landmarks"] = np.zeros(NUM_LANDMARKS, dtype=bool)

            self._store_state(result["image_positions"], result["world_positions"], measured_valid, timestamp)
            return result

        filtered_image, image_valid = self._filter_array(image_positions, self.previous_image_positions, confidence, measured_valid, timestamp)
        filtered_world, world_valid = self._filter_array(world_positions, self.previous_world_positions, confidence, measured_valid, timestamp)

        valid = image_valid & world_valid
        velocity = self._calculate_velocity(filtered_world, valid, timestamp)

        result = dict(skeleton)
        result["image_positions"] = filtered_image
        result["world_positions"] = filtered_world
        result["world_velocities"] = velocity
        result["velocities"] = velocity
        result["confidence"] = np.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0)
        # A held landmark must not be transmitted with the current frame's
        # near-zero detector confidence. Use the LAST genuinely observed
        # confidence with time decay; never extend beyond invalid_hold_seconds.
        held = valid & ~measured_valid
        effective = result["confidence"].copy()
        for index in np.flatnonzero(held):
            age = max(0.0, timestamp - self.last_valid_timestamp[index])
            effective[index] = self.last_measured_confidence[index] * np.exp(
                -self.held_confidence_decay_per_second * age
            )
        self.last_measured_confidence[measured_valid] = result["confidence"][measured_valid]
        result["controller_confidence"] = effective
        result["held_landmarks"] = held
        result["measured_valid"] = measured_valid
        result["valid"] = valid

        self._store_state(filtered_image, filtered_world, valid, timestamp)

        return result

    def _filter_array(
        self,
        current: np.ndarray,
        previous: Optional[np.ndarray],
        confidence: np.ndarray,
        measured_valid: np.ndarray,
        timestamp: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        output = np.zeros_like(current, dtype=np.float32)
        output_valid = np.zeros(NUM_LANDMARKS, dtype=bool)

        for index in range(NUM_LANDMARKS):
            previous_valid = previous is not None and np.all(np.isfinite(previous[index]))

            if measured_valid[index]:
                self.last_valid_timestamp[index] = timestamp

                if not previous_valid:
                    output[index] = current[index]
                else:
                    alpha = self.alpha_high if confidence[index] >= self.high_confidence else self.alpha_low
                    output[index] = alpha * current[index] + (1.0 - alpha) * previous[index]

                output_valid[index] = True
                continue

            last_valid = self.last_valid_timestamp[index]
            hold = previous_valid and np.isfinite(last_valid) and timestamp - last_valid <= self.invalid_hold_seconds

            if hold:
                output[index] = previous[index]
                output_valid[index] = True
            elif previous_valid:
                output[index] = previous[index]
            elif np.all(np.isfinite(current[index])):
                output[index] = current[index]

        return np.nan_to_num(output), output_valid

    def _calculate_velocity(self, current: np.ndarray, valid: np.ndarray, timestamp: float) -> np.ndarray:
        velocity = np.zeros_like(current, dtype=np.float32)

        if self.previous_world_positions is None or self.previous_valid is None or self.previous_timestamp is None:
            return velocity

        dt = timestamp - self.previous_timestamp

        if not np.isfinite(dt) or dt <= 1e-6 or dt >= 1.0:
            return velocity

        usable = valid & self.previous_valid
        velocity[usable] = (current[usable] - self.previous_world_positions[usable]) / dt

        return np.nan_to_num(velocity)

    def _store_state(self, image_positions: np.ndarray, world_positions: np.ndarray, valid: np.ndarray, timestamp: float) -> None:
        self.previous_image_positions = image_positions.copy()
        self.previous_world_positions = world_positions.copy()
        self.previous_valid = valid.copy()
        self.previous_timestamp = float(timestamp)

    @staticmethod
    def _validate_inputs(image_positions: np.ndarray, world_positions: np.ndarray, confidence: np.ndarray) -> None:
        if image_positions.shape != (NUM_LANDMARKS, 3):
            raise ValueError(f"image_positions must have shape ({NUM_LANDMARKS}, 3).")

        if world_positions.shape != (NUM_LANDMARKS, 3):
            raise ValueError(f"world_positions must have shape ({NUM_LANDMARKS}, 3).")

        if confidence.shape != (NUM_LANDMARKS,):
            raise ValueError(f"confidence must have shape ({NUM_LANDMARKS},).")

    def reset(self) -> None:
        self.previous_image_positions: Optional[np.ndarray] = None
        self.previous_world_positions: Optional[np.ndarray] = None
        self.previous_valid: Optional[np.ndarray] = None
        self.previous_timestamp: Optional[float] = None
        self.last_valid_timestamp = np.full(NUM_LANDMARKS, np.nan, dtype=np.float64)
        self.last_measured_confidence = np.zeros(NUM_LANDMARKS, dtype=np.float32)