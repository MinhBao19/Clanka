from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import mediapipe as mp
import yaml
from mediapipe.tasks import python


class HandLandmarker:
    """MediaPipe Hand Landmarker wrapper configured entirely from YAML."""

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

        if "hand" not in mediapipe:
            raise KeyError("Missing required configuration section: mediapipe.hand")

        hand = mediapipe["hand"]

        if not isinstance(hand, dict):
            raise ValueError("mediapipe.hand must be a YAML mapping.")

        HandLandmarker._validate_config(hand)

        return hand

    @staticmethod
    def _validate_config(config: Dict[str, Any]) -> None:
        required = ["model_path", "delegate", "num_hands", "confidence"]

        for key in required:
            if key not in config:
                raise KeyError(f"Missing required setting: mediapipe.hand.{key}")

        confidence = config["confidence"]

        if not isinstance(confidence, dict):
            raise ValueError("mediapipe.hand.confidence must be a YAML mapping.")

        for key in ("detection", "presence", "tracking"):
            if key not in confidence:
                raise KeyError(f"Missing required setting: mediapipe.hand.confidence.{key}")

            value = float(confidence[key])

            if not 0.0 <= value <= 1.0:
                raise ValueError(f"mediapipe.hand.confidence.{key} must be between 0 and 1.")

        delegate = str(config["delegate"]).lower()

        if delegate not in ("cpu", "gpu"):
            raise ValueError("mediapipe.hand.delegate must be either 'cpu' or 'gpu'.")

        if int(config["num_hands"]) < 1:
            raise ValueError("mediapipe.hand.num_hands must be at least 1.")

    def _create_detector(self):
        delegate = self._create_delegate(str(self.config["delegate"]))

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.config["model_path"]), delegate=delegate),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=int(self.config["num_hands"]),
            min_hand_detection_confidence=float(self.config["confidence"]["detection"]),
            min_hand_presence_confidence=float(self.config["confidence"]["presence"]),
            min_tracking_confidence=float(self.config["confidence"]["tracking"]),
        )

        detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

        print(f"[HandLandmarker] Delegate: {str(self.config['delegate']).upper()}")
        print(f"[HandLandmarker] Model: {self.config['model_path']}")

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