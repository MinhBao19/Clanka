from pathlib import Path
import time

import yaml

from clanka_perception.camera import Camera
from clanka_perception.detector import ObjectDetector
from clanka_perception.depth.geometric import (
    GeometricDepthEstimator
)

from clanka_perception.tracker import ObjectTracker

ROOT = Path(__file__).resolve().parents[2]


class PerceptionPipeline:

    def __init__(
        self,
        config_dir: str | Path | None = None
    ):
        self.tracker = ObjectTracker(
            max_distance_px=120,
            max_missed_frames=5
        )

        # Keep all your existing initialisation code below.
        self.config_dir = (
            Path(config_dir)
            if config_dir is not None
            else ROOT / "config"
        )

        self.camera_config = self.load_config(
            "camera.yaml"
        )["camera"]

        self.detector_config = self.load_config(
            "detector.yaml"
        )["detector"]

        self.pipeline_config = self.load_config(
            "pipeline.yaml"
        )["pipeline"]

        self.objects = self.load_config(
            "objects.yaml"
        )["objects"]

        self.camera = self.create_camera()
        self.detector = self.create_detector()
        self.depth_estimator = self.create_depth_estimator()

        self.latest_observation = None
        self.latest_frame = None
        self.running = False

    def load_config(self, filename):
        path = self.config_dir / filename

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:
            return yaml.safe_load(file)

    def create_camera(self):
        config = self.camera_config

        return Camera(
            source=config["source"],
            camera_id=config["id"],
            width=config["width"],
            height=config["height"],
            fps=config["fps"],
            backend=config["backend"]
        )

    def create_detector(self):
        config = self.detector_config

        return ObjectDetector(
            model_path=config["model"],
            classes=config["classes"],
            label_map=config["label_map"],
            confidence=config["confidence"],
            iou=config["iou"],
            image_size=config["image_size"],
            device=config["device"]
        )

    def create_depth_estimator(self):

        if not self.pipeline_config["enable_depth"]:
            return None

        config = self.load_config(
            "depth.yaml"
        )["depth"]

        required = [
            "focal_length_px",
            "calibration_width",
            "calibration_height"
        ]

        calibrated = all(
            config.get(key) is not None
            and config[key] > 0
            for key in required
        )

        if not calibrated:
            if self.pipeline_config["allow_uncalibrated"]:
                print(
                    "Warning: Camera is not calibrated. "
                    "Physical positions unavailable."
                )
                return None

            raise RuntimeError(
                "Camera calibration required."
            )

        return GeometricDepthEstimator(
            focal_length_px=config["focal_length_px"],
            calibration_width=config["calibration_width"],
            calibration_height=config["calibration_height"],
            objects=self.objects,
            min_bbox_height_px=config["min_bbox_height_px"],
            min_depth_m=config["min_depth_m"],
            max_depth_m=config["max_depth_m"]
        )

    def start(self):
        if self.running:
            return

        self.camera.start()
        self.running = True

    def stop(self):
        self.camera.stop()
        self.running = False

        self.latest_frame = None
        self.latest_observation = None

    def update(self):

        if not self.running:
            raise RuntimeError(
                "Perception pipeline is not running."
            )

        frame = self.camera.read()

        if frame is None:
            self.latest_observation = None
            self.latest_frame = None
            return None

        start = time.perf_counter()

        detections = self.detector.detect(
            frame.image
        )

        objects = []

        for detection in detections:

            obj = detection.to_dict()

            obj.update({
                "visible": True,
                "dimensions": self.objects.get(
                    detection.label
                ),
                "depth_m": None,
                "distance_m": None,
                "camera_position_m": None,
                "depth_valid": False,
                "position_valid": False,
                "depth_method": None,
                "depth_reason": "Depth unavailable"
            })

            if self.depth_estimator is not None:

                estimate = self.depth_estimator.estimate(
                    detection,
                    frame.width,
                    frame.height
                )

                obj.update({
                    "depth_m": estimate.depth_m,
                    "distance_m": estimate.distance_m,
                    "camera_position_m":
                        estimate.camera_position_m,
                    "depth_valid": estimate.valid,
                    "depth_method": estimate.method,
                    "depth_reason": estimate.reason
                })

            objects.append(obj)

        objects = self.tracker.update(objects)

        processing_ms = (
            time.perf_counter() - start
        ) * 1000

        observation = {
            "schema_version": "0.3",
            "camera_id": frame.camera_id,
            "timestamp": frame.timestamp,
            "frame_id": frame.frame_id,
            "image_size": [
                frame.width,
                frame.height
            ],
            "coordinate_frame": "camera_optical",
            "position_units": "metres",
            "image_units": "pixels",
            "calibration_loaded":
                self.depth_estimator is not None,
            "position_valid": False,
            "processing_ms": processing_ms,
            "objects": objects
        }

        self.latest_frame = frame
        self.latest_observation = observation

        return observation

    def get_latest_observation(self):
        return self.latest_observation

    def get_object(self, label: str):

        observation = self.latest_observation

        if observation is None:
            return None

        candidates = [
            obj
            for obj in observation["objects"]
            if obj["label"] == label
            and obj["visible"]
        ]

        if not candidates:
            return None

        return max(
            candidates,
            key=lambda obj: obj["confidence"]
        )

    def __enter__(self):
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):
        self.stop()