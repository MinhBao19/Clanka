from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml


class PoseRecorder:
    """Record processed skeletons according to perception.yaml."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.output_directory = Path(self.config["output_directory"])
        self.session_name = str(self.config["session_name"])
        self.save_jsonl = bool(self.config["save_jsonl"])
        self.save_npz = bool(self.config["save_npz"])
        self.flush_every = int(self.config["flush_every"])

        if self.flush_every < 1:
            raise ValueError("recording.flush_every must be >= 1.")

        self.frames: List[Dict[str, Any]] = []
        self.frame_counter = 0
        self.jsonl_file = None

        if self.enabled:
            self.output_directory.mkdir(parents=True, exist_ok=True)

            if self.save_jsonl:
                path = self.output_directory / f"{self.session_name}.jsonl"
                self.jsonl_file = path.open("w", encoding="utf-8")

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        section = config.get("recording")

        if not isinstance(section, dict):
            raise KeyError("Missing required configuration section: recording")

        required = ["enabled", "output_directory", "session_name", "save_jsonl", "save_npz", "flush_every"]

        for key in required:
            if key not in section:
                raise KeyError(f"Missing required configuration setting: recording.{key}")

        return section

    def record(self, skeleton: Dict[str, Any]) -> None:
        if not self.enabled:
            return

        record = {
            "frame_index": self.frame_counter,
            "timestamp": float(skeleton["timestamp"]),
            "joint_names": list(skeleton["joint_names"]),
            "image_positions": self._serialise(skeleton["image_positions"]),
            "world_positions": self._serialise(skeleton["world_positions"]),
            "body_positions": self._serialise(skeleton["body_positions"]),
            "normalised_body_positions": self._serialise(skeleton["normalised_body_positions"]),
            "world_velocities": self._serialise(skeleton["world_velocities"]),
            "body_velocities": self._serialise(skeleton["body_velocities"]),
            "normalised_body_velocities": self._serialise(skeleton["normalised_body_velocities"]),
            "confidence": self._serialise(skeleton["confidence"]),
            "valid": self._serialise(skeleton["valid"]),
            "body_scale": float(skeleton["body_scale"]),
            "body_frame_mode": str(skeleton["body_frame_mode"]),
            "source_coordinate_frame": str(skeleton["source_coordinate_frame"]),
            "source_transition_active": bool(skeleton.get("source_transition_active", False)),
            "pose_guard_blocked": bool(skeleton.get("pose_guard_blocked", False)),
            "pose_rejection_reasons": self._serialise(skeleton.get("pose_rejection_reasons", {})),
            "realsense_candidate_rejections": self._serialise(skeleton.get("realsense_candidate_rejections", {})),
            "camera_positions": self._serialise(skeleton.get("camera_positions")),
            "camera_position_valid": self._serialise(skeleton.get("camera_position_valid")),
            "landmark_depth_metres": self._serialise(skeleton.get("landmark_depth_metres")),
            "depth_quality": self._serialise(skeleton.get("depth_quality")),
            "measured_valid": self._serialise(skeleton.get("measured_valid")),
            "hands": self._serialise(skeleton.get("hands", {})),
        }

        self.frames.append(record)

        if self.jsonl_file is not None:
            self.jsonl_file.write(json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n")

            if (self.frame_counter + 1) % self.flush_every == 0:
                self.jsonl_file.flush()

        self.frame_counter += 1

    def save_npz_file(self) -> Optional[Path]:
        if not self.enabled or not self.save_npz or not self.frames:
            return None

        path = self.output_directory / f"{self.session_name}.npz"

        np.savez_compressed(
            path,
            timestamps=np.asarray([frame["timestamp"] for frame in self.frames], dtype=np.float64),
            joint_names=np.asarray(self.frames[0]["joint_names"], dtype=str),
            body_positions=np.asarray([frame["body_positions"] for frame in self.frames], dtype=np.float32),
            normalised_body_positions=np.asarray([frame["normalised_body_positions"] for frame in self.frames], dtype=np.float32),
            body_velocities=np.asarray([frame["body_velocities"] for frame in self.frames], dtype=np.float32),
            confidence=np.asarray([frame["confidence"] for frame in self.frames], dtype=np.float32),
            valid=np.asarray([frame["valid"] for frame in self.frames], dtype=bool),
        )

        return path

    def close(self) -> None:
        if self.enabled and self.save_npz:
            self.save_npz_file()

        if self.jsonl_file is not None:
            self.jsonl_file.flush()
            self.jsonl_file.close()
            self.jsonl_file = None

    @classmethod
    def _serialise(cls, value: Any) -> Any:
        if value is None:
            return None

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, dict):
            return {key: cls._serialise(item) for key, item in value.items()}

        if isinstance(value, (list, tuple)):
            return [cls._serialise(item) for item in value]

        return value