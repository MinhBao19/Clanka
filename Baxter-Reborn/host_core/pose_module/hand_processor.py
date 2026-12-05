from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from pose_module.hand_orientation_stabilizer import HandOrientationStabilizer


class HandProcessor:
    """
    Convert MediaPipe hand landmarks into canonical body coordinates
    and calculate hand orientation.

    Canonical body convention:
        +x = forward
        +y = anatomical left
        +z = up
    """

    WRIST = 0
    INDEX_MCP = 5
    MIDDLE_MCP = 9
    PINKY_MCP = 17

    POSE_LEFT_WRIST = 15
    POSE_RIGHT_WRIST = 16

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.minimum_axis_length = float(self.config["minimum_axis_length"])

        self._validate_config()
        self.orientation_filter = HandOrientationStabilizer(self.config["orientation_filter"])

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Perception configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        if "hand_processing" not in config:
            raise KeyError("Missing required configuration section: hand_processing")

        section = config["hand_processing"]

        if not isinstance(section, dict):
            raise ValueError("hand_processing must be a YAML mapping.")

        for key in ("enabled", "minimum_axis_length", "association_max_image_distance", "orientation_filter"):
            if key not in section:
                raise KeyError(f"Missing required configuration setting: hand_processing.{key}")

        return section

    def _validate_config(self) -> None:
        if self.minimum_axis_length <= 0.0:
            raise ValueError("hand_processing.minimum_axis_length must be > 0.")
        self.association_max_image_distance = float(self.config["association_max_image_distance"])
        if not 0 < self.association_max_image_distance <= 1.0:
            raise ValueError("hand_processing.association_max_image_distance must be in (0, 1].")

    def process(self, hand_result: Any, skeleton: Dict[str, Any]) -> Dict[str, Any]:
        output = {
            "left": self._invalid("not_detected"),
            "right": self._invalid("not_detected"),
        }

        if not self.enabled:
            return output

        body_rotation = np.asarray(skeleton["body_rotation"], dtype=np.float32)
        body_positions = np.asarray(skeleton["body_positions"], dtype=np.float32)

        if body_rotation.shape != (3, 3):
            raise ValueError(f"body_rotation must have shape (3, 3), received {body_rotation.shape}.")

        if body_positions.ndim != 2 or body_positions.shape[1] != 3:
            raise ValueError("body_positions must have shape (N, 3).")

        assignments = self._associate_hands(hand_result, skeleton) if hand_result is not None and hand_result.hand_landmarks else {}
        hand_landmarks = [] if hand_result is None or not hand_result.hand_landmarks else hand_result.hand_landmarks
        for hand_index, image_landmarks in enumerate(hand_landmarks):
            side = assignments.get(hand_index)

            if side is None:
                continue

            world_landmarks = self._get_world_landmarks(hand_result, hand_index)

            if world_landmarks is None:
                output[side] = self._invalid("missing_world_landmarks")
                continue

            image_positions = self._landmarks_to_array(image_landmarks)
            world_positions = self._landmarks_to_array(world_landmarks)

            if image_positions.shape != (21, 3) or world_positions.shape != (21, 3):
                output[side] = self._invalid("invalid_landmark_count")
                continue

            body_hand_positions = self._transform_to_body(
                world_positions=world_positions,
                body_rotation=body_rotation,
                pose_wrist=body_positions[self.POSE_LEFT_WRIST if side == "left" else self.POSE_RIGHT_WRIST],
            )

            orientation = self._calculate_orientation(body_hand_positions)
            filtered = self.orientation_filter.update(
                side, orientation, float(skeleton["timestamp"]),
                wrist_position=body_positions[self.POSE_LEFT_WRIST if side == "left" else self.POSE_RIGHT_WRIST],
            )
            if filtered is not None:
                orientation = filtered

            output[side] = {
                "valid": bool(orientation["valid"]),
                "source": "mediapipe_hand_landmarker",
                "image_positions": image_positions,
                "world_positions": world_positions,
                "body_positions": body_hand_positions,
                "orientation": orientation,
            }

        # Brief hand-model dropouts may reuse the last valid orientation,
        # but never beyond the configured timeout. Body-arm validity is
        # independently checked by PosePublisher and the controller.
        for side in ("left", "right"):
            if not output[side]["valid"]:
                wrist_index = self.POSE_LEFT_WRIST if side == "left" else self.POSE_RIGHT_WRIST
                if bool(np.asarray(skeleton.get("valid", np.zeros(33, dtype=bool)))[wrist_index]):
                    held = self.orientation_filter.update(
                        side, None, float(skeleton["timestamp"]),
                        wrist_position=body_positions[wrist_index],
                    )
                    if held is not None:
                        output[side] = {
                            "valid": True, "source": "brief_orientation_hold",
                            "image_positions": None, "world_positions": None,
                            "body_positions": None, "orientation": held,
                        }
        return output

    def _associate_hands(self, hand_result, skeleton):
        """Match hands to pose wrists in image coordinates, one-to-one.

        MediaPipe handedness may flip when two hands overlap. A hand farther
        than the configured radius from a visible pose wrist is not assigned
        to that arm. Fall back to handedness only when no pose wrist is valid.
        """
        pose_images = skeleton.get("image_positions")
        pose_valid = skeleton.get("valid")
        if pose_images is None or pose_valid is None:
            return {i: self._get_handedness(hand_result, i)
                    for i in range(len(hand_result.hand_landmarks))}
        images = np.asarray(pose_images, dtype=float)
        valid = np.asarray(pose_valid, dtype=bool)
        sides = {}
        for side, index in (("left", self.POSE_LEFT_WRIST), ("right", self.POSE_RIGHT_WRIST)):
            if index < len(valid) and valid[index] and np.all(np.isfinite(images[index, :2])):
                sides[side] = images[index, :2]
        if not sides:
            return {i: self._get_handedness(hand_result, i)
                    for i in range(len(hand_result.hand_landmarks))}
        pairs = []
        for i, landmarks in enumerate(hand_result.hand_landmarks):
            hand_xy = np.array([landmarks[0].x, landmarks[0].y], dtype=float)
            if not np.all(np.isfinite(hand_xy)):
                continue
            for side, wrist_xy in sides.items():
                distance = float(np.linalg.norm(hand_xy - wrist_xy))
                if distance <= self.association_max_image_distance:
                    pairs.append((distance, i, side))
        assignments = {}
        assigned_sides = set()
        for _, index, side in sorted(pairs):
            if index not in assignments and side not in assigned_sides:
                assignments[index] = side
                assigned_sides.add(side)
        # A side with an invisible pose wrist may still be assigned from
        # handedness, but never overwrite an image-distance association.
        for index in range(len(hand_result.hand_landmarks)):
            if index not in assignments:
                side = self._get_handedness(hand_result, index)
                if side not in sides and side not in assigned_sides:
                    assignments[index] = side
                    assigned_sides.add(side)
        return assignments

    @staticmethod
    def _landmarks_to_array(landmarks) -> np.ndarray:
        return np.asarray([[float(p.x), float(p.y), float(p.z)] for p in landmarks], dtype=np.float32)

    def _transform_to_body(
        self,
        world_positions: np.ndarray,
        body_rotation: np.ndarray,
        pose_wrist: np.ndarray,
    ) -> np.ndarray:
        relative = world_positions - world_positions[self.WRIST]
        relative_body = relative @ body_rotation
        return (relative_body + pose_wrist).astype(np.float32)

    def _calculate_orientation(self, positions: np.ndarray) -> Dict[str, Any]:
        wrist = positions[self.WRIST]
        index_mcp = positions[self.INDEX_MCP]
        middle_mcp = positions[self.MIDDLE_MCP]
        pinky_mcp = positions[self.PINKY_MCP]

        forward = self._normalise(middle_mcp - wrist)

        if forward is None:
            return self._invalid_orientation("degenerate_forward")

        across = index_mcp - pinky_mcp
        across -= np.dot(across, forward) * forward
        across = self._normalise(across)

        if across is None:
            return self._invalid_orientation("degenerate_across")

        palm_normal = self._normalise(np.cross(forward, across))

        if palm_normal is None:
            return self._invalid_orientation("degenerate_normal")

        across = self._normalise(np.cross(palm_normal, forward))

        if across is None:
            return self._invalid_orientation("degenerate_across")

        rotation = np.column_stack((forward, across, palm_normal)).astype(np.float32)
        determinant = float(np.linalg.det(rotation))

        if not np.all(np.isfinite(rotation)) or abs(determinant - 1.0) > 1e-3:
            return self._invalid_orientation("invalid_rotation")

        quaternion = self._rotation_matrix_to_quaternion(rotation)

        return {
            "valid": True,
            "forward": forward.astype(np.float32),
            "across": across.astype(np.float32),
            "palm_normal": palm_normal.astype(np.float32),
            "rotation_matrix": rotation,
            "quaternion": quaternion.astype(np.float32),
        }

    def _normalise(self, vector: np.ndarray) -> Optional[np.ndarray]:
        magnitude = float(np.linalg.norm(vector))

        if not np.isfinite(magnitude) or magnitude < self.minimum_axis_length:
            return None

        return vector / magnitude

    @staticmethod
    def _get_world_landmarks(hand_result: Any, hand_index: int):
        if not hand_result.hand_world_landmarks or hand_index >= len(hand_result.hand_world_landmarks):
            return None

        return hand_result.hand_world_landmarks[hand_index]

    @staticmethod
    def _get_handedness(hand_result: Any, hand_index: int) -> Optional[str]:
        if not hand_result.handedness or hand_index >= len(hand_result.handedness):
            return None

        categories = hand_result.handedness[hand_index]

        if not categories:
            return None

        label = str(categories[0].category_name).lower()

        if label in ("left", "right"):
            return label

        return None

    @staticmethod
    def _invalid(reason: str) -> Dict[str, Any]:
        return {
            "valid": False,
            "source": "mediapipe_hand_landmarker",
            "reason": reason,
            "image_positions": None,
            "world_positions": None,
            "body_positions": None,
            "orientation": None,
        }

    @staticmethod
    def _invalid_orientation(reason: str) -> Dict[str, Any]:
        return {
            "valid": False,
            "reason": reason,
            "forward": None,
            "across": None,
            "palm_normal": None,
            "rotation_matrix": None,
            "quaternion": None,
        }

    @staticmethod
    def _rotation_matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
        trace = float(np.trace(matrix))

        if trace > 0.0:
            s = np.sqrt(trace + 1.0) * 2.0
            w = 0.25 * s
            x = (matrix[2, 1] - matrix[1, 2]) / s
            y = (matrix[0, 2] - matrix[2, 0]) / s
            z = (matrix[1, 0] - matrix[0, 1]) / s

        elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
            s = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / s
            x = 0.25 * s
            y = (matrix[0, 1] + matrix[1, 0]) / s
            z = (matrix[0, 2] + matrix[2, 0]) / s

        elif matrix[1, 1] > matrix[2, 2]:
            s = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / s
            x = (matrix[0, 1] + matrix[1, 0]) / s
            y = 0.25 * s
            z = (matrix[1, 2] + matrix[2, 1]) / s

        else:
            s = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / s
            x = (matrix[0, 2] + matrix[2, 0]) / s
            y = (matrix[1, 2] + matrix[2, 1]) / s
            z = 0.25 * s

        quaternion = np.asarray([x, y, z, w], dtype=np.float32)
        magnitude = float(np.linalg.norm(quaternion))

        if magnitude > 0.0:
            quaternion /= magnitude

        return quaternion