from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np


class PacketBuilder:
    """Build the generic human_pose packet."""

    VERSION = "2.0"

    def build(self, skeleton: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_skeleton(skeleton)

        joint_names = list(skeleton["joint_names"])

        packet = {
            "schema": "human_pose",
            "version": self.VERSION,
            "timestamp": float(skeleton["timestamp"]),
            "source_coordinate_frame": str(skeleton["source_coordinate_frame"]),
            "coordinate_frame": str(skeleton["coordinate_frame"]),
            "coordinate_system": dict(skeleton["coordinate_system"]),
            "body_frame_mode": str(skeleton["body_frame_mode"]),
            "body_reference_valid": bool(skeleton["body_reference_valid"]),
            "body_scale": float(skeleton["body_scale"]),
            "joint_count": len(joint_names),
            "joints": [],
            "hands": self._serialise_hands(skeleton.get("hands", {})),
        }

        for index, name in enumerate(joint_names):
            packet["joints"].append({
                "name": str(name),
                "image_position": self._vector(skeleton["image_positions"][index]),
                "world_position": self._vector(skeleton["world_positions"][index]),
                "body_position": self._vector(skeleton["body_positions"][index]),
                "normalised_body_position": self._vector(skeleton["normalised_body_positions"][index]),
                "world_velocity": self._vector(skeleton["world_velocities"][index]),
                "body_velocity": self._vector(skeleton["body_velocities"][index]),
                "normalised_body_velocity": self._vector(skeleton["normalised_body_velocities"][index]),
                "confidence": float(skeleton["confidence"][index]),
                "valid": bool(skeleton["valid"][index]),
            })

        return packet

    @staticmethod
    def _validate_skeleton(skeleton: Dict[str, Any]) -> None:
        required = [
            "timestamp",
            "joint_names",
            "image_positions",
            "world_positions",
            "body_positions",
            "normalised_body_positions",
            "world_velocities",
            "body_velocities",
            "normalised_body_velocities",
            "confidence",
            "valid",
            "body_scale",
            "body_frame_mode",
            "body_reference_valid",
            "coordinate_frame",
            "source_coordinate_frame",
            "coordinate_system",
        ]

        missing = [key for key in required if key not in skeleton]

        if missing:
            raise ValueError("Skeleton is missing required fields: " + ", ".join(missing))

    @classmethod
    def _serialise_hands(cls, hands: Any) -> Dict[str, Any]:
        if not isinstance(hands, dict):
            return {}

        output = {}

        for side in ("left", "right"):
            hand = hands.get(side)

            if not isinstance(hand, dict):
                continue

            output[side] = {
                "valid": bool(hand.get("valid", False)),
                "source": hand.get("source"),
                "image_positions": cls._optional_array(hand.get("image_positions")),
                "world_positions": cls._optional_array(hand.get("world_positions")),
                "body_positions": cls._optional_array(hand.get("body_positions")),
                "orientation": cls._serialise_orientation(hand.get("orientation")),
            }

            if "reason" in hand:
                output[side]["reason"] = str(hand["reason"])

        return output

    @classmethod
    def _serialise_orientation(cls, orientation: Any) -> Any:
        if not isinstance(orientation, dict):
            return None

        output = {
            "valid": bool(orientation.get("valid", False)),
            "forward": cls._optional_array(orientation.get("forward")),
            "across": cls._optional_array(orientation.get("across")),
            "palm_normal": cls._optional_array(orientation.get("palm_normal")),
            "rotation_matrix": cls._optional_array(orientation.get("rotation_matrix")),
            "quaternion": cls._optional_array(orientation.get("quaternion")),
        }

        if "reason" in orientation:
            output["reason"] = str(orientation["reason"])

        return output

    @staticmethod
    def _vector(value: Any) -> list:
        array = np.asarray(value, dtype=np.float32)

        if array.shape != (3,):
            raise ValueError(f"Expected vector with shape (3,), received {array.shape}.")

        return array.astype(float).tolist()

    @staticmethod
    def _optional_array(value: Any) -> Any:
        if value is None:
            return None

        return np.asarray(value).astype(float).tolist()

    @staticmethod
    def to_json(packet: Dict[str, Any]) -> str:
        return json.dumps(packet, separators=(",", ":"), ensure_ascii=True, allow_nan=False)