from pathlib import Path
import json
import time
from xmlrpc.client import Error as XmlRpcError

import numpy as np
import yaml

from clanka_perception.calibration import lookup_ros_calibration, rigid_transform
from clanka_perception.camera import Camera, RosCamera
from clanka_perception.depth.geometric import (
    GeometricDepthEstimator
)

from clanka_perception.tracker import ObjectTracker

ROOT = Path(__file__).resolve().parents[2]


class PerceptionPipeline:

    def __init__(
        self,
        config_dir: str | Path | None = None,
        camera_config: Path | None = None,
        calibration: Path | None = None,
        display: bool | None = None,
    ):
        self.tracker = ObjectTracker(
            max_distance_px=120,
            max_missed_frames=5
        )

        self.config_dir = (
            Path(config_dir)
            if config_dir is not None
            else ROOT / "config"
        )

        self.camera_config = self.load_config(camera_config or "camera.yaml")["camera"]
        self.calibration_url = self.camera_config.get("calibration_url")
        self.base_from_camera = None
        self.intrinsics = None
        if calibration is not None:
            data = json.loads(calibration.read_text())
            self.intrinsics = data["camera"]
            self.calibration_url = None
            matrix = data.get("base_from_camera")
            if matrix is not None:
                self.base_from_camera = rigid_transform(matrix)
        self.depth_config = self.load_config("depth.yaml")["depth"]

        self.detector_config = self.load_config(
            "detector.yaml"
        )["detector"]

        self.pipeline_config = self.load_config(
            "pipeline.yaml"
        )["pipeline"]
        if display is not None:
            self.pipeline_config["display"] = display

        self.objects = self.load_config(
            "objects.yaml"
        )["objects"]

        self.camera = self.create_camera()
        self.detector = self.create_detector()
        self.depth_estimator = (
            None if self.calibration_url else self.create_depth_estimator(self.intrinsics)
        )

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
        if config["backend"] == "ros1":
            return RosCamera(config)
        if self.calibration_url:
            raise ValueError("A ROS calibration service requires the ros1 camera backend")

        return Camera(
            source=config["source"],
            camera_id=config["id"],
            width=config["width"],
            height=config["height"],
            fps=config["fps"],
            backend=config["backend"]
        )

    def create_detector(self):
        from clanka_perception.detector import ObjectDetector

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

    def create_depth_estimator(self, intrinsics=None):

        if not self.pipeline_config["enable_depth"]:
            return None

        config = self.depth_config
        if intrinsics is not None:
            return GeometricDepthEstimator(
                focal_length_px=intrinsics["fy"],
                fx=intrinsics["fx"], cx=intrinsics["cx"], cy=intrinsics["cy"],
                distortion=intrinsics.get("distortion", ()),
                calibration_width=intrinsics["width"], calibration_height=intrinsics["height"],
                objects=self.objects, min_bbox_height_px=config["min_bbox_height_px"],
                min_depth_m=config["min_depth_m"], max_depth_m=config["max_depth_m"],
            )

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

    def frame_calibration(self, frame):
        if not self.calibration_url:
            optical_frame = self.intrinsics and self.intrinsics.get("optical_frame_id")
            if optical_frame and frame.optical_frame and optical_frame.strip("/") != frame.optical_frame.strip("/"):
                return None, None, "Image frame differs from the calibration"
            return self.depth_estimator, self.base_from_camera, None
        try:
            intrinsics, transform = lookup_ros_calibration(self.calibration_url, frame)
            if self.intrinsics != intrinsics:
                self.depth_estimator = self.create_depth_estimator(intrinsics)
                self.intrinsics = intrinsics
            return self.depth_estimator, transform, None
        except (OSError, XmlRpcError, KeyError, TypeError, ValueError) as exc:
            return None, None, str(exc)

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
        estimator, base_from_camera, calibration_error = self.frame_calibration(frame)
        coordinate_frame = "baxter_base" if base_from_camera is not None else "camera_optical"
        up_camera = base_from_camera[2, :3] if base_from_camera is not None else (0, -1, 0)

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
                "coordinate_frame": coordinate_frame,
                "center_position_m": None,
                "base_position_m": None,
                "top_center_m": None,
                "opening_center_m": None,
                "depth_method": None,
                "depth_reason": calibration_error or "Depth unavailable"
            })

            if estimator is not None:

                estimate = estimator.estimate(
                    detection,
                    frame.width,
                    frame.height,
                    up_camera,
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
                if estimate.valid:
                    center = np.asarray(estimate.camera_position_m)
                    up = np.asarray(up_camera)
                    if base_from_camera is not None:
                        center = base_from_camera[:3, :3] @ center + base_from_camera[:3, 3]
                        up = np.array([0, 0, 1])
                    offset = up * (obj["dimensions"]["height_m"] / 2)
                    top = (center + offset).tolist()
                    obj.update(position_valid=True, center_position_m=center.tolist(),
                               base_position_m=(center - offset).tolist(), top_center_m=top,
                               opening_center_m=top if detection.label == "cup" else None)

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
            "coordinate_frame": coordinate_frame,
            "position_units": "metres",
            "image_units": "pixels",
            "calibration_loaded": estimator is not None,
            "calibration_error": calibration_error,
            "optical_frame_id": frame.optical_frame,
            "source_stamp": frame.source_stamp,
            "position_valid": any(obj["position_valid"] for obj in objects),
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
