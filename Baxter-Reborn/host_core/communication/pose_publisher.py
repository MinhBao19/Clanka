from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


LANDMARK_INDICES = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}


class PosePublisher:
    """Publish controller-ready upper-body pose packets to OCRA."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.host = str(self.config["destination_host"])
        self.port = int(self.config["destination_port"])
        self.max_fps = float(self.config["max_fps"])

        self.minimum_interval = 1.0 / self.max_fps
        self.last_send_time = 0.0
        self.sequence_id = 0

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    @staticmethod
    def _load_config(
        config_path: str | Path,
    ) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(
                "Controller network configuration "
                f"does not exist: {path}"
            )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError(
                "Controller network configuration "
                "must contain a YAML mapping."
            )

        if "pose" not in config:
            raise KeyError(
                "Missing required configuration "
                "section: pose"
            )

        pose_config = config["pose"]

        if not isinstance(
            pose_config,
            dict,
        ):
            raise ValueError(
                "pose must be a YAML mapping."
            )

        if "publisher" not in pose_config:
            raise KeyError(
                "Missing required configuration "
                "section: pose.publisher"
            )

        section = pose_config[
            "publisher"
        ]

        if not isinstance(
            section,
            dict,
        ):
            raise ValueError(
                "pose.publisher must be "
                "a YAML mapping."
            )

        for key in (
            "destination_host",
            "destination_port",
            "max_fps",
        ):
            if key not in section:
                raise KeyError(
                    "Missing required configuration "
                    f"setting: pose.publisher.{key}"
                )

        if float(
            section["max_fps"]
        ) <= 0.0:
            raise ValueError(
                "pose.publisher.max_fps must be > 0."
            )

        return section

    def publish(self, skeleton: Dict[str, Any], timestamp: float) -> bool:
        current_time = time.monotonic()

        if current_time - self.last_send_time < self.minimum_interval:
            return False

        packet = self._build_packet(skeleton, timestamp)
        payload = json.dumps(packet, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")

        self.socket.sendto(payload, (self.host, self.port))

        self.last_send_time = current_time
        self.sequence_id += 1

        return True

    def _build_packet(self, skeleton: Dict[str, Any], timestamp: float) -> Dict[str, Any]:
        positions = np.asarray(skeleton["body_positions"], dtype=np.float32)
        velocities = np.asarray(skeleton["body_velocities"], dtype=np.float32)
        confidence = np.asarray(skeleton.get("controller_confidence", skeleton["confidence"]), dtype=np.float32)
        held = np.asarray(skeleton.get("held_landmarks", np.zeros(len(confidence), dtype=bool)), dtype=bool)
        valid = np.asarray(skeleton["valid"], dtype=bool)

        landmarks = {}

        for name, index in LANDMARK_INDICES.items():
            landmark_valid = bool(valid[index] and np.all(np.isfinite(positions[index])))

            landmarks[name] = {
                "position": positions[index].astype(float).tolist() if landmark_valid else None,
                "velocity": velocities[index].astype(float).tolist() if landmark_valid else None,
                "confidence": float(confidence[index]),
                "valid": landmark_valid,
                "held": bool(held[index]),
            }

        arms = {
            "left": {
                "valid": bool(
                    landmarks["left_shoulder"]["valid"]
                    and landmarks["left_elbow"]["valid"]
                    and landmarks["left_wrist"]["valid"]
                )
            },
            "right": {
                "valid": bool(
                    landmarks["right_shoulder"]["valid"]
                    and landmarks["right_elbow"]["valid"]
                    and landmarks["right_wrist"]["valid"]
                )
            },
        }

        # Degraded reference frames and camera-source changes must never
        # reach OCRA as fresh targets. Preserve raw landmarks for diagnostics
        # while marking both arms invalid so each worker enters safe hold.
        guard_blocked = bool(
            skeleton.get("body_frame_mode") == "fallback"
            or skeleton.get("body_reference_valid") is False
            or skeleton.get("source_transition_active", False)
            or skeleton.get("pose_guard_blocked", False)
        )
        if guard_blocked:
            for side in ("left", "right"):
                arms[side]["valid"] = False

        hands = self._build_hand_data(skeleton.get("hands", {}))
        for side in ("left", "right"):
            if not arms[side]["valid"] and side in hands:
                hands[side]["valid"] = False
                orientation = hands[side].get("orientation")
                if isinstance(orientation, dict):
                    orientation["valid"] = False

        return {
            "message_type": "upper_body_pose",
            "sequence_id": int(self.sequence_id),
            "timestamp": float(timestamp),
            "coordinate_system": dict(skeleton["coordinate_system"]),
            "landmarks": landmarks,
            "arms": arms,
            "hands": hands,
            # Optional diagnostics: distinguishes RealSense/MediaPipe source
            # switches from controller or optimiser faults in JSONL logs.
            "perception_metadata": {
                "coordinate_source": skeleton.get("source_coordinate_frame"),
                "body_frame_mode": skeleton.get("body_frame_mode"),
                "realsense_active": bool(skeleton.get("realsense_active", False)),
                "source_transition_active": bool(skeleton.get("source_transition_active", False)),
                "source_transition_remaining": int(skeleton.get("source_transition_remaining", 0)),
                "pose_guard_blocked": guard_blocked,
                "pose_rejection_reasons": skeleton.get("pose_rejection_reasons", {}),
                "realsense_candidate_rejections": skeleton.get("realsense_candidate_rejections", {}),
                "raw_arm_landmarks": self._raw_arm_landmarks(skeleton),
                "raw_depth_quality": self._raw_arm_scalars(skeleton.get("depth_quality")),
                "raw_depth_metres": self._raw_arm_scalars(skeleton.get("landmark_depth_metres")),
                "nose_forward_alignment": (
                    float(skeleton["nose_forward_alignment"])
                    if skeleton.get("nose_forward_alignment") is not None else None
                ),
            },
        }

    @staticmethod
    def _raw_arm_landmarks(skeleton: Dict[str, Any]) -> Dict[str, Any]:
        """Small source-level snapshot retained in controller experiment JSONL.

        This records only six arm landmarks, not full RGB/depth frames. The
        MediaPipe positions have already passed through SkeletonFilter.
        """
        output: Dict[str, Any] = {}
        for name, key, valid_key in (
            ("mediapipe_world_filtered", "world_positions", "measured_valid"),
            ("realsense_camera", "camera_positions", "camera_position_valid"),
        ):
            positions = skeleton.get(key)
            if positions is None:
                continue
            positions = np.asarray(positions, dtype=np.float32)
            if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] <= 16:
                continue
            valid = np.asarray(
                skeleton.get(valid_key, skeleton.get("valid", np.zeros(len(positions), dtype=bool))),
                dtype=bool,
            )
            if valid.shape != (len(positions),):
                continue
            points = {}
            for landmark, index in LANDMARK_INDICES.items():
                points[landmark] = (
                    positions[index].astype(float).tolist()
                    if valid[index] and np.all(np.isfinite(positions[index])) else None
                )
            output[name] = points
        return output

    @staticmethod
    def _raw_arm_scalars(values: Any) -> Dict[str, Any]:
        if values is None:
            return {}
        array = np.asarray(values, dtype=np.float32)
        if array.ndim != 1 or len(array) <= 16:
            return {}
        return {
            name: (float(array[index]) if np.isfinite(array[index]) else None)
            for name, index in LANDMARK_INDICES.items()
        }

    @staticmethod
    def _build_hand_data(hands: Any) -> Dict[str, Any]:
        if not isinstance(hands, dict):
            return {}

        output = {}

        for side in ("left", "right"):
            hand = hands.get(side)

            if not isinstance(hand, dict):
                continue

            orientation = hand.get("orientation")

            output[side] = {
                "valid": bool(hand.get("valid", False)),
                "orientation": {
                    "valid": bool(orientation.get("valid", False)),
                    "forward": PosePublisher._optional_list(orientation.get("forward")),
                    "across": PosePublisher._optional_list(orientation.get("across")),
                    "palm_normal": PosePublisher._optional_list(orientation.get("palm_normal")),
                    "rotation_matrix": PosePublisher._optional_list(orientation.get("rotation_matrix")),
                    "quaternion": PosePublisher._optional_list(orientation.get("quaternion")),
                } if isinstance(orientation, dict) else None,
            }

        return output

    @staticmethod
    def _optional_list(value: Any) -> Any:
        if value is None:
            return None

        return np.asarray(value).astype(float).tolist()

    def close(self) -> None:
        self.socket.close()