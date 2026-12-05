from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import mediapipe as mp
import yaml
from mediapipe.tasks import python


class PoseLandmarker:
    """MediaPipe Pose Landmarker wrapper configured entirely from YAML."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)
        self.detector = self._create_detector()

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"MediaPipe configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("MediaPipe configuration must contain a YAML mapping.")

        if "mediapipe" not in config:
            raise KeyError("Missing required configuration section: mediapipe")

        mediapipe = config["mediapipe"]

        if not isinstance(mediapipe, dict):
            raise ValueError("mediapipe must be a YAML mapping.")

        if "pose" not in mediapipe:
            raise KeyError("Missing required configuration section: mediapipe.pose")

        pose = mediapipe["pose"]

        if not isinstance(pose, dict):
            raise ValueError("mediapipe.pose must be a YAML mapping.")

        PoseLandmarker._validate_config(pose)

        return pose

    @staticmethod
    def _validate_config(config: Dict[str, Any]) -> None:
        required = ["model_path", "delegate", "num_poses", "confidence", "output_segmentation_masks"]

        for key in required:
            if key not in config:
                raise KeyError(f"Missing required setting: mediapipe.pose.{key}")

        confidence = config["confidence"]

        if not isinstance(confidence, dict):
            raise ValueError("mediapipe.pose.confidence must be a YAML mapping.")

        for key in ("detection", "presence", "tracking"):
            if key not in confidence:
                raise KeyError(f"Missing required setting: mediapipe.pose.confidence.{key}")

            value = float(confidence[key])

            if not 0.0 <= value <= 1.0:
                raise ValueError(f"mediapipe.pose.confidence.{key} must be between 0 and 1.")

        delegate = str(config["delegate"]).lower()

        if delegate not in ("cpu", "gpu"):
            raise ValueError("mediapipe.pose.delegate must be either 'cpu' or 'gpu'.")

        if int(config["num_poses"]) < 1:
            raise ValueError("mediapipe.pose.num_poses must be at least 1.")

        if not isinstance(config["output_segmentation_masks"], bool):
            raise ValueError("mediapipe.pose.output_segmentation_masks must be true or false.")

    def _create_detector(self):
        delegate = self._create_delegate(str(self.config["delegate"]))

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.config["model_path"]), delegate=delegate),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=int(self.config["num_poses"]),
            min_pose_detection_confidence=float(self.config["confidence"]["detection"]),
            min_pose_presence_confidence=float(self.config["confidence"]["presence"]),
            min_tracking_confidence=float(self.config["confidence"]["tracking"]),
            output_segmentation_masks=bool(self.config["output_segmentation_masks"]),
        )

        detector = mp.tasks.vision.PoseLandmarker.create_from_options(options)

        print(f"[PoseLandmarker] Delegate: {str(self.config['delegate']).upper()}")
        print(f"[PoseLandmarker] Model: {self.config['model_path']}")

        return detector

    @staticmethod
    def _create_delegate(delegate_name: str):
        delegate_name = delegate_name.lower()

        if delegate_name == "gpu":
            return python.BaseOptions.Delegate.GPU

        if delegate_name == "cpu":
            return python.BaseOptions.Delegate.CPU

        raise ValueError(f"Unsupported MediaPipe delegate: {delegate_name}")

    def detect(self, image: mp.Image, timestamp_ms: int):
        if timestamp_ms < 0:
            raise ValueError("timestamp_ms must be non-negative.")

        return self.detector.detect_for_video(image, int(timestamp_ms))

    def close(self) -> None:
        if self.detector is not None:
            self.detector.close()