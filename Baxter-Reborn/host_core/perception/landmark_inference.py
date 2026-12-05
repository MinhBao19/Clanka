from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import mediapipe as mp
import yaml

from perception.hand_landmarker import HandLandmarker
from perception.pose_landmarker import PoseLandmarker


class LandmarkInference:
    """Run the pose and hand landmark models on a shared MediaPipe image."""

    def __init__(self, perception_config_path: str | Path, mediapipe_config_path: str | Path) -> None:
        self.config = self._load_config(perception_config_path)

        pose_config = self.config["pose"]
        hand_config = self.config["hands"]

        self.pose_enabled = bool(pose_config["enabled"])
        self.hand_enabled = bool(hand_config["enabled"])

        self.pose_every_n_frames = int(pose_config["every_n_frames"])
        self.hand_every_n_frames = int(hand_config["every_n_frames"])
        self.parallel = bool(self.config["parallel"])

        self._validate_config()

        self.pose_landmarker: Optional[PoseLandmarker] = None
        self.hand_landmarker: Optional[HandLandmarker] = None

        if self.pose_enabled:
            self.pose_landmarker = PoseLandmarker(mediapipe_config_path)

        if self.hand_enabled:
            self.hand_landmarker = HandLandmarker(mediapipe_config_path)

        self.executor: Optional[ThreadPoolExecutor] = None

        if self.parallel and self.pose_enabled and self.hand_enabled:
            self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="landmark")

        self.frame_index = 0
        self.last_pose_result: Any = None
        self.last_hand_result: Any = None

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Perception configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        if "inference" not in config:
            raise KeyError("Missing required configuration section: inference")

        inference = config["inference"]

        if not isinstance(inference, dict):
            raise ValueError("inference must be a YAML mapping.")

        for key in ("pose", "hands", "parallel"):
            if key not in inference:
                raise KeyError(f"Missing required configuration setting: inference.{key}")

        for model_name in ("pose", "hands"):
            model_config = inference[model_name]

            if not isinstance(model_config, dict):
                raise ValueError(f"inference.{model_name} must be a YAML mapping.")

            for key in ("enabled", "every_n_frames"):
                if key not in model_config:
                    raise KeyError(f"Missing required configuration setting: inference.{model_name}.{key}")

        return inference

    def _validate_config(self) -> None:
        if self.pose_every_n_frames < 1:
            raise ValueError("inference.pose.every_n_frames must be at least 1.")

        if self.hand_every_n_frames < 1:
            raise ValueError("inference.hands.every_n_frames must be at least 1.")

        if not isinstance(self.parallel, bool):
            raise ValueError("inference.parallel must be true or false.")

    def process(self, frame, timestamp_seconds: float) -> Dict[str, Any]:
        timestamp_ms = int(timestamp_seconds * 1000.0)
        image = self._create_mediapipe_image(frame)

        run_pose = self.pose_enabled and self.frame_index % self.pose_every_n_frames == 0
        run_hands = self.hand_enabled and self.frame_index % self.hand_every_n_frames == 0

        pose_result = self.last_pose_result
        hand_result = self.last_hand_result

        if self.parallel and run_pose and run_hands:
            pose_result, hand_result = self._run_parallel(image, timestamp_ms)
        else:
            if run_pose:
                pose_result = self._run_pose(image, timestamp_ms)

            if run_hands:
                hand_result = self._run_hands(image, timestamp_ms)

        if run_pose:
            self.last_pose_result = pose_result

        if run_hands:
            self.last_hand_result = hand_result

        result = {
            "pose_result": pose_result,
            "hand_result": hand_result,
            "pose_updated": run_pose,
            "hands_updated": run_hands,
            "frame_index": self.frame_index,
            "timestamp": float(timestamp_seconds),
            "timestamp_ms": timestamp_ms,
        }

        self.frame_index += 1

        return result

    @staticmethod
    def _create_mediapipe_image(frame) -> mp.Image:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    def _run_parallel(self, image: mp.Image, timestamp_ms: int):
        if self.executor is None:
            raise RuntimeError("Parallel inference was requested but the executor is unavailable.")

        pose_future = self.executor.submit(self._run_pose, image, timestamp_ms)
        hand_future = self.executor.submit(self._run_hands, image, timestamp_ms)

        return pose_future.result(), hand_future.result()

    def _run_pose(self, image: mp.Image, timestamp_ms: int):
        if self.pose_landmarker is None:
            return None

        return self.pose_landmarker.detect(image, timestamp_ms)

    def _run_hands(self, image: mp.Image, timestamp_ms: int):
        if self.hand_landmarker is None:
            return None

        return self.hand_landmarker.detect(image, timestamp_ms)

    def reset(self) -> None:
        self.frame_index = 0
        self.last_pose_result = None
        self.last_hand_result = None

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None

        if self.pose_landmarker is not None:
            self.pose_landmarker.close()
            self.pose_landmarker = None

        if self.hand_landmarker is not None:
            self.hand_landmarker.close()
            self.hand_landmarker = None