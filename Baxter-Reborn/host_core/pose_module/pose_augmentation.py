from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


class PoseAugmenter:
    """Apply controller-specific coordinate correction to a pose copy."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.axis_sign = np.asarray(self.config["axis_sign"], dtype=np.float32)

        self._validate_config()

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Perception configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        if "controller_pose" not in config:
            raise KeyError("Missing required configuration section: controller_pose")

        section = config["controller_pose"]

        if not isinstance(section, dict):
            raise ValueError("controller_pose must be a YAML mapping.")

        for key in ("enabled", "axis_sign"):
            if key not in section:
                raise KeyError(f"Missing required configuration setting: controller_pose.{key}")

        return section

    def _validate_config(self) -> None:
        if self.axis_sign.shape != (3,):
            raise ValueError("controller_pose.axis_sign must contain exactly three values.")

        if not np.all(np.isin(self.axis_sign, (-1.0, 1.0))):
            raise ValueError("controller_pose.axis_sign values must be either 1.0 or -1.0.")
        if np.prod(self.axis_sign) != 1.0:
            raise ValueError("controller_pose.axis_sign must preserve handedness (product +1) for proper hand rotations.")

    def apply(self, skeleton: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return skeleton

        result = dict(skeleton)

        body_positions = np.asarray(skeleton["body_positions"], dtype=np.float32)
        body_velocities = np.asarray(skeleton["body_velocities"], dtype=np.float32)
        normalised_positions = np.asarray(skeleton["normalised_body_positions"], dtype=np.float32)
        normalised_velocities = np.asarray(skeleton["normalised_body_velocities"], dtype=np.float32)

        result["body_positions"] = body_positions * self.axis_sign
        result["body_velocities"] = body_velocities * self.axis_sign
        result["normalised_body_positions"] = normalised_positions * self.axis_sign
        result["normalised_body_velocities"] = normalised_velocities * self.axis_sign

        if "hands" in skeleton:
            result["hands"] = self._transform_hands(skeleton["hands"])

        result["controller_frame_correction_applied"] = True
        result["controller_axis_sign"] = self.axis_sign.astype(float).tolist()

        return result

    def _transform_hands(self, hands: Any) -> Any:
        if not isinstance(hands, dict):
            return hands

        output = {}

        for side, hand in hands.items():
            if not isinstance(hand, dict):
                output[side] = hand
                continue

            transformed = dict(hand)

            if hand.get("body_positions") is not None:
                transformed["body_positions"] = np.asarray(hand["body_positions"], dtype=np.float32) * self.axis_sign

            orientation = hand.get("orientation")

            if isinstance(orientation, dict) and orientation.get("valid", False):
                transformed["orientation"] = self._transform_orientation(orientation)

            output[side] = transformed

        return output

    def _transform_orientation(self, orientation: Dict[str, Any]) -> Dict[str, Any]:
        output = dict(orientation)

        for key in ("forward", "across", "palm_normal"):
            value = orientation.get(key)

            if value is not None:
                output[key] = np.asarray(value, dtype=np.float32) * self.axis_sign

        rotation = orientation.get("rotation_matrix")

        if rotation is not None:
            rotation = np.asarray(rotation, dtype=np.float32)
            corrected = np.diag(self.axis_sign) @ rotation
            output["rotation_matrix"] = corrected
            # Keep the quaternion consistent with the corrected matrix.
            output["quaternion"] = Rotation.from_matrix(corrected).as_quat().astype(np.float32)

        return output