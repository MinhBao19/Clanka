from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


class CoordinateTransformer:
    """
    Transform pose landmarks into the canonical human body frame.

    Output convention:
        +x = forward
        +y = anatomical left
        +z = up
        units = metres
    """

    NOSE = 0

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12

    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14

    LEFT_WRIST = 15
    RIGHT_WRIST = 16

    LEFT_HIP = 23
    RIGHT_HIP = 24

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.reference_confidence = float(self.config["reference_confidence"])
        self.minimum_axis_length = float(self.config["minimum_axis_length"])
        self.use_nose_for_forward = bool(self.config["use_nose_for_forward"])
        self.swap_left_right = bool(self.config["swap_left_right"])

        realsense = self.config["realsense"]

        self.realsense_min_arm_valid_ratio = float(realsense["minimum_arm_valid_ratio"])
        self.realsense_enable_frames = int(realsense["enable_after_frames"])
        self.realsense_disable_frames = int(realsense["disable_after_frames"])

        self.source_transition_frames = int(self.config["source_transition_frames"])

        # Strictly YAML-driven, source-aware geometric/temporal validity checks.
        quality = self.config["pose_validation"]
        self.minimum_shoulder_span = float(quality["minimum_shoulder_span_metres"])
        self.maximum_shoulder_span = float(quality["maximum_shoulder_span_metres"])
        self.minimum_upper_arm = float(quality["minimum_upper_arm_metres"])
        self.maximum_upper_arm = float(quality["maximum_upper_arm_metres"])
        self.minimum_forearm = float(quality["minimum_forearm_metres"])
        self.maximum_forearm = float(quality["maximum_forearm_metres"])
        self.maximum_relative_step = float(quality["maximum_relative_step_metres"])
        self.maximum_relative_speed = float(quality["maximum_relative_speed_metres_per_second"])
        self.maximum_observation_gap = float(quality["maximum_observation_gap_seconds"])
        self.minimum_depth_quality = float(realsense["minimum_depth_quality"])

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

        if "coordinate_transform" not in config:
            raise KeyError("Missing required configuration section: coordinate_transform")

        section = config["coordinate_transform"]

        if not isinstance(section, dict):
            raise ValueError("coordinate_transform must be a YAML mapping.")

        required = [
            "enabled",
            "reference_confidence",
            "minimum_axis_length",
            "use_nose_for_forward",
            "swap_left_right",
            "realsense",
            "source_transition_frames",
        ]

        for key in required:
            if key not in section:
                raise KeyError(f"Missing required configuration setting: coordinate_transform.{key}")

        realsense = section["realsense"]

        if not isinstance(realsense, dict):
            raise ValueError("coordinate_transform.realsense must be a YAML mapping.")

        for key in ("minimum_arm_valid_ratio", "enable_after_frames", "disable_after_frames", "minimum_depth_quality"):
            if key not in realsense:
                raise KeyError(f"Missing required configuration setting: coordinate_transform.realsense.{key}")

        quality = section.get("pose_validation")
        if not isinstance(quality, dict):
            raise KeyError("Missing required configuration section: coordinate_transform.pose_validation")
        for key in (
            "minimum_shoulder_span_metres", "maximum_shoulder_span_metres",
            "minimum_upper_arm_metres", "maximum_upper_arm_metres",
            "minimum_forearm_metres", "maximum_forearm_metres",
            "maximum_relative_step_metres",
            "maximum_relative_speed_metres_per_second",
            "maximum_observation_gap_seconds",
        ):
            if key not in quality:
                raise KeyError(f"Missing required configuration setting: coordinate_transform.pose_validation.{key}")

        return section

    def _validate_config(self) -> None:
        if not 0.0 <= self.reference_confidence <= 1.0:
            raise ValueError("coordinate_transform.reference_confidence must be between 0 and 1.")

        if self.minimum_axis_length <= 0.0:
            raise ValueError("coordinate_transform.minimum_axis_length must be > 0.")

        if not 0.0 <= self.realsense_min_arm_valid_ratio <= 1.0:
            raise ValueError("coordinate_transform.realsense.minimum_arm_valid_ratio must be between 0 and 1.")

        if self.realsense_enable_frames < 1:
            raise ValueError("coordinate_transform.realsense.enable_after_frames must be >= 1.")

        if self.realsense_disable_frames < 1:
            raise ValueError("coordinate_transform.realsense.disable_after_frames must be >= 1.")

        if self.source_transition_frames < 0:
            raise ValueError("coordinate_transform.source_transition_frames must be >= 0.")

        if not 0.0 <= self.minimum_depth_quality <= 1.0:
            raise ValueError("coordinate_transform.realsense.minimum_depth_quality must be in [0, 1].")
        for name, low, high in (
            ("shoulder_span", self.minimum_shoulder_span, self.maximum_shoulder_span),
            ("upper_arm", self.minimum_upper_arm, self.maximum_upper_arm),
            ("forearm", self.minimum_forearm, self.maximum_forearm),
        ):
            if not 0.0 < low < high:
                raise ValueError(f"coordinate_transform.pose_validation.{name} bounds must satisfy 0 < min < max.")
        if self.maximum_relative_step <= 0.0 or self.maximum_relative_speed <= 0.0:
            raise ValueError("pose_validation relative step and speed limits must be positive.")
        if self.maximum_observation_gap <= 0.0:
            raise ValueError("pose_validation.maximum_observation_gap_seconds must be positive.")

    def transform(self, skeleton: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return skeleton

        timestamp = float(skeleton["timestamp"])
        confidence = np.asarray(skeleton["confidence"], dtype=np.float32)
        base_valid = np.asarray(skeleton["valid"], dtype=bool)

        source_positions, source_valid, source_name, source_changed = self._select_source(
            skeleton, base_valid, timestamp
        )

        shoulders_valid = self._references_valid(
            source_valid,
            confidence,
            (self.LEFT_SHOULDER, self.RIGHT_SHOULDER),
        )

        hips_valid = self._references_valid(
            source_valid,
            confidence,
            (self.LEFT_HIP, self.RIGHT_HIP),
        )

        # A fresh per-frame diagnostic; never carry a previous nose result.
        self._last_nose_forward_alignment = None

        if shoulders_valid and hips_valid:
            try:
                body_positions, origin, rotation = self._full_body_transform(source_positions, source_valid)
                frame_mode = "full_body"
            except ValueError:
                # Degenerate hip/shoulder geometry must not crash perception.
                body_positions, origin, rotation = self._upper_body_transform(source_positions, source_name)
                frame_mode = "upper_body"
        elif shoulders_valid:
            body_positions, origin, rotation = self._upper_body_transform(source_positions, source_name)
            frame_mode = "upper_body"
        else:
            body_positions, origin, rotation = self._fallback_transform(source_positions, source_name)
            frame_mode = "fallback"

        # Do NOT interpolate MediaPipe and metric RealSense skeletons. Their
        # origin and scale differ, and interpolating a formerly invalid wrist
        # can create a fictitious 1-metre forearm. Instead quarantine the
        # controller output for N frames while the new source stabilises.
        transition_active = self._advance_source_transition(source_changed)
        body_velocities = (
            np.zeros_like(body_positions, dtype=np.float32)
            if transition_active else self._calculate_velocity(body_positions, timestamp)
        )
        body_scale = self._calculate_scale(body_positions, source_valid)

        result = dict(skeleton)

        result["valid"] = source_valid
        result["body_positions"] = body_positions.astype(np.float32)
        result["body_velocities"] = body_velocities.astype(np.float32)
        result["normalised_body_positions"] = (body_positions / body_scale).astype(np.float32)
        result["normalised_body_velocities"] = (body_velocities / body_scale).astype(np.float32)

        result["body_origin"] = origin.astype(np.float32)
        result["body_rotation"] = rotation.astype(np.float32)
        result["body_scale"] = float(body_scale)

        result["coordinate_frame"] = "human_body_frame"
        result["source_coordinate_frame"] = source_name
        result["body_frame_mode"] = frame_mode
        result["body_reference_valid"] = frame_mode != "fallback"
        result["nose_forward_alignment"] = self._last_nose_forward_alignment

        result["coordinate_system"] = {
            "units": "metres",
            "x_axis": "forward",
            "y_axis": "anatomical_left",
            "z_axis": "up",
        }

        result["realsense_active"] = source_name == "realsense_camera"
        result["source_transition_active"] = transition_active
        result["source_transition_remaining"] = self._transition_remaining
        result["pose_rejection_reasons"] = self._last_source_rejections.get(source_name, {})
        result["realsense_candidate_rejections"] = self._last_source_rejections.get("realsense_camera", {})
        result["pose_guard_blocked"] = frame_mode == "fallback" or transition_active

        self.previous_body_positions = body_positions.copy()
        self.previous_timestamp = timestamp

        return result

    def _select_source(
        self,
        skeleton: Dict[str, Any],
        base_valid: np.ndarray,
        timestamp: float,
    ) -> tuple[np.ndarray, np.ndarray, str, bool]:
        world_positions = np.asarray(skeleton["world_positions"], dtype=np.float32)
        world_valid = base_valid & np.all(np.isfinite(world_positions), axis=1)
        world_valid, world_rejections = self._validate_source_pose(
            world_positions, world_valid, "mediapipe_world", timestamp
        )
        self._last_source_rejections = {"mediapipe_world": world_rejections}

        camera_positions_raw = skeleton.get("camera_positions")
        camera_valid_raw = skeleton.get("camera_position_valid")
        realsense_available = camera_positions_raw is not None and camera_valid_raw is not None

        if realsense_available:
            camera_positions = np.asarray(camera_positions_raw, dtype=np.float32)
            camera_valid = np.asarray(camera_valid_raw, dtype=bool).copy()
            camera_valid &= base_valid
            camera_valid &= np.asarray(skeleton.get("measured_valid", base_valid), dtype=bool)
            camera_valid &= np.all(np.isfinite(camera_positions), axis=1)
            # A high MediaPipe confidence does not establish good depth.
            depth_quality = skeleton.get("depth_quality")
            if depth_quality is not None:
                quality = np.asarray(depth_quality, dtype=np.float32)
                camera_valid &= np.isfinite(quality) & (quality >= self.minimum_depth_quality)
            camera_valid, camera_rejections = self._validate_source_pose(
                camera_positions, camera_valid, "realsense_camera", timestamp
            )
            realsense_eligible = self._realsense_eligible(camera_valid)
        else:
            camera_positions = None
            camera_valid = None
            camera_rejections = {}
            realsense_eligible = False
        self._last_source_rejections["realsense_camera"] = camera_rejections

        previous_source = self.active_source
        if realsense_eligible:
            self.realsense_good_frames += 1
            self.realsense_bad_frames = 0
        else:
            self.realsense_bad_frames += 1
            self.realsense_good_frames = 0

        if self.active_source == "mediapipe_world" and self.realsense_good_frames >= self.realsense_enable_frames:
            self.active_source = "realsense_camera"
        if self.active_source == "realsense_camera" and self.realsense_bad_frames >= self.realsense_disable_frames:
            self.active_source = "mediapipe_world"

        source_changed = previous_source != self.active_source
        if self.active_source == "realsense_camera" and camera_positions is not None and camera_valid is not None:
            return camera_positions, camera_valid, "realsense_camera", source_changed
        return world_positions, world_valid, "mediapipe_world", source_changed

    def _validate_source_pose(
        self, positions: np.ndarray, valid: np.ndarray, source: str, timestamp: float
    ) -> tuple[np.ndarray, Dict[str, list[str]]]:
        """Reject impossible bones and shoulder-relative jumps per source/arm.

        Keep last accepted references on a rejected frame, so a single depth
        outlier cannot contaminate the next temporal comparison. Re-check
        both sources independently even when one is currently inactive.
        """
        valid = valid.copy()
        reasons: Dict[str, list[str]] = {"left": [], "right": [], "frame": []}
        if valid[self.LEFT_SHOULDER] and valid[self.RIGHT_SHOULDER]:
            span = float(np.linalg.norm(positions[self.LEFT_SHOULDER] - positions[self.RIGHT_SHOULDER]))
            if not self.minimum_shoulder_span <= span <= self.maximum_shoulder_span:
                valid[[self.LEFT_SHOULDER, self.RIGHT_SHOULDER]] = False
                reasons["frame"].append("shoulder_span_out_of_range")

        for side, (shoulder, elbow, wrist) in {
            "left": (self.LEFT_SHOULDER, self.LEFT_ELBOW, self.LEFT_WRIST),
            "right": (self.RIGHT_SHOULDER, self.RIGHT_ELBOW, self.RIGHT_WRIST),
        }.items():
            if not valid[shoulder]:
                valid[[elbow, wrist]] = False
                continue
            if valid[elbow]:
                upper = float(np.linalg.norm(positions[elbow] - positions[shoulder]))
                if not self.minimum_upper_arm <= upper <= self.maximum_upper_arm:
                    valid[[elbow, wrist]] = False
                    reasons[side].append("upper_arm_length_out_of_range")
            if valid[elbow] and valid[wrist]:
                forearm = float(np.linalg.norm(positions[wrist] - positions[elbow]))
                if not self.minimum_forearm <= forearm <= self.maximum_forearm:
                    valid[wrist] = False
                    reasons[side].append("forearm_length_out_of_range")

            if not (valid[shoulder] and valid[elbow] and valid[wrist]):
                continue
            elbow_relative = positions[elbow] - positions[shoulder]
            wrist_relative = positions[wrist] - positions[shoulder]
            key = (source, side)
            previous = self._previous_relative_pose.get(key)
            if previous is not None:
                previous_time, previous_elbow, previous_wrist = previous
                dt = timestamp - previous_time
                if 0.0 < dt <= self.maximum_observation_gap:
                    allowed = self.maximum_relative_step + self.maximum_relative_speed * dt
                    if np.linalg.norm(elbow_relative - previous_elbow) > allowed:
                        valid[[elbow, wrist]] = False
                        reasons[side].append("elbow_relative_jump")
                    elif np.linalg.norm(wrist_relative - previous_wrist) > allowed:
                        valid[wrist] = False
                        reasons[side].append("wrist_relative_jump")
            if valid[elbow] and valid[wrist]:
                self._previous_relative_pose[key] = (
                    timestamp, elbow_relative.copy(), wrist_relative.copy()
                )
        return valid, {key: value for key, value in reasons.items() if value}

    def _realsense_eligible(self, valid: np.ndarray) -> bool:
        important = (
            self.LEFT_SHOULDER,
            self.RIGHT_SHOULDER,
            self.LEFT_ELBOW,
            self.RIGHT_ELBOW,
            self.LEFT_WRIST,
            self.RIGHT_WRIST,
        )

        if not valid[self.LEFT_SHOULDER] or not valid[self.RIGHT_SHOULDER]:
            return False

        valid_count = sum(bool(valid[index]) for index in important)
        return valid_count / len(important) >= self.realsense_min_arm_valid_ratio

    def _full_body_transform(
        self,
        positions: np.ndarray,
        valid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        left_shoulder_index = self.RIGHT_SHOULDER if self.swap_left_right else self.LEFT_SHOULDER
        right_shoulder_index = self.LEFT_SHOULDER if self.swap_left_right else self.RIGHT_SHOULDER
        left_hip_index = self.RIGHT_HIP if self.swap_left_right else self.LEFT_HIP
        right_hip_index = self.LEFT_HIP if self.swap_left_right else self.RIGHT_HIP

        left_shoulder = positions[left_shoulder_index]
        right_shoulder = positions[right_shoulder_index]
        left_hip = positions[left_hip_index]
        right_hip = positions[right_hip_index]

        shoulder_center = (left_shoulder + right_shoulder) * 0.5
        hip_center = (left_hip + right_hip) * 0.5

        up = self._normalise(shoulder_center - hip_center)

        left = left_shoulder - right_shoulder
        left -= np.dot(left, up) * up
        left = self._normalise(left)

        # Anatomical left and up uniquely determine forward in a right-handed
        # body frame. Never reverse forward to follow a noisy nose depth value:
        # doing so reverses anatomical left as well after re-orthogonalisation.
        forward = self._normalise(np.cross(left, up))

        if self.use_nose_for_forward and valid[self.NOSE]:
            nose_direction = positions[self.NOSE] - shoulder_center
            nose_direction -= np.dot(nose_direction, up) * up

            if np.linalg.norm(nose_direction) >= self.minimum_axis_length:
                nose_direction = self._normalise(nose_direction)
                self._last_nose_forward_alignment = float(np.dot(forward, nose_direction))

        left = self._normalise(np.cross(up, forward))
        forward = self._normalise(np.cross(left, up))

        rotation = np.column_stack((forward, left, up)).astype(np.float32)
        body_positions = (positions - hip_center) @ rotation

        return body_positions, hip_center, rotation

    def _upper_body_transform(
        self,
        positions: np.ndarray,
        source_name: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        left_index = self.RIGHT_SHOULDER if self.swap_left_right else self.LEFT_SHOULDER
        right_index = self.LEFT_SHOULDER if self.swap_left_right else self.RIGHT_SHOULDER

        shoulder_center = (positions[left_index] + positions[right_index]) * 0.5
        centered = positions - shoulder_center

        if source_name == "realsense_camera":
            body_positions = self._map_realsense(centered)
            rotation = self._realsense_rotation()
        else:
            body_positions = self._map_mediapipe(centered)
            rotation = self._mediapipe_rotation()

        return body_positions, shoulder_center, rotation

    def _fallback_transform(
        self,
        positions: np.ndarray,
        source_name: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        origin = np.zeros(3, dtype=np.float32)

        if source_name == "realsense_camera":
            return self._map_realsense(positions), origin, self._realsense_rotation()

        return self._map_mediapipe(positions), origin, self._mediapipe_rotation()

    @staticmethod
    def _map_mediapipe(vectors: np.ndarray) -> np.ndarray:
        output = np.empty_like(vectors, dtype=np.float32)
        output[:, 0] = -vectors[:, 2]
        output[:, 1] = vectors[:, 0]
        output[:, 2] = -vectors[:, 1]
        return output

    @staticmethod
    def _map_realsense(vectors: np.ndarray) -> np.ndarray:
        output = np.empty_like(vectors, dtype=np.float32)
        output[:, 0] = -vectors[:, 2]
        # Camera +X is the anatomical left of a front-facing person.
        # Using -X here reflects the body and reverses the two arms.
        output[:, 1] = vectors[:, 0]
        output[:, 2] = -vectors[:, 1]
        return output

    @staticmethod
    def _mediapipe_rotation() -> np.ndarray:
        return np.asarray(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _realsense_rotation() -> np.ndarray:
        # RealSense optical coordinates: +X right, +Y down, +Z away.
        # Canonical human coordinates: +X forward, +Y anatomical left, +Z up.
        # This MUST be a proper rotation (determinant +1), not a reflection.
        return np.asarray(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

    def _advance_source_transition(self, source_changed: bool) -> bool:
        """Quarantine a source change instead of blending incompatible poses."""
        if source_changed:
            self._transition_remaining = self.source_transition_frames
        active = self._transition_remaining > 0
        if active:
            self._transition_remaining -= 1
        return active

    def _calculate_velocity(self, positions: np.ndarray, timestamp: float) -> np.ndarray:
        velocity = np.zeros_like(positions, dtype=np.float32)

        if self.previous_body_positions is None or self.previous_timestamp is None:
            return velocity

        dt = timestamp - self.previous_timestamp

        if not np.isfinite(dt) or dt <= 1e-6 or dt >= 1.0:
            return velocity

        return np.nan_to_num((positions - self.previous_body_positions) / dt).astype(np.float32)

    def _calculate_scale(self, positions: np.ndarray, valid: np.ndarray) -> float:
        if not valid[self.LEFT_SHOULDER] or not valid[self.RIGHT_SHOULDER]:
            return 1.0

        scale = float(np.linalg.norm(positions[self.LEFT_SHOULDER] - positions[self.RIGHT_SHOULDER]))

        if not np.isfinite(scale) or scale < self.minimum_axis_length:
            return 1.0

        return scale

    def _references_valid(
        self,
        valid: np.ndarray,
        confidence: np.ndarray,
        indices: tuple[int, ...],
    ) -> bool:
        return all(valid[index] and confidence[index] >= self.reference_confidence for index in indices)

    def _normalise(self, vector: np.ndarray) -> np.ndarray:
        magnitude = float(np.linalg.norm(vector))

        if not np.isfinite(magnitude) or magnitude < self.minimum_axis_length:
            raise ValueError("Cannot construct body axis from a zero-length vector.")

        return vector / magnitude

    def reset(self) -> None:
        self.active_source = "mediapipe_world"
        self.realsense_good_frames = 0
        self.realsense_bad_frames = 0

        self.previous_body_positions: Optional[np.ndarray] = None
        self.previous_timestamp: Optional[float] = None

        self._transition_remaining = 0
        self._last_nose_forward_alignment: Optional[float] = None
        self._last_source_rejections: Dict[str, Dict[str, list[str]]] = {}
        self._previous_relative_pose: Dict[tuple[str, str], tuple[float, np.ndarray, np.ndarray]] = {}