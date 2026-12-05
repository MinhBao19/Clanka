from dataclasses import dataclass
from typing import Optional
import time

import cv2
import numpy as np


@dataclass
class CameraFrame:
    camera_id: str
    timestamp: float
    frame_id: int
    image: np.ndarray
    source_stamp: tuple[int, int] | None = None
    optical_frame: str | None = None

    @property
    def width(self) -> int:
        return self.image.shape[1]

    @property
    def height(self) -> int:
        return self.image.shape[0]


class Camera:
    def __init__(
        self,
        source: int | str = 0,
        camera_id: str = "workspace_camera",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        backend: str = "auto"
    ):
        self.source = source
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend

        self.capture = None
        self.frame_id = 0

    def start(self) -> None:
        if self.capture is not None:
            return

        backends = {
            "auto": cv2.CAP_ANY,
            "dshow": cv2.CAP_DSHOW,
            "msmf": cv2.CAP_MSMF,
            "ffmpeg": cv2.CAP_FFMPEG,
            "v4l2": cv2.CAP_V4L2
        }

        if self.backend not in backends:
            raise ValueError(
                f"Unknown backend: {self.backend}"
            )

        self.capture = cv2.VideoCapture(
            self.source,
            backends[self.backend]
        )

        if not self.capture.isOpened():
            self.stop()

            raise RuntimeError(
                f"Cannot open camera: {self.source}"
            )

        # Apply capture settings to local cameras.
        if isinstance(self.source, int):
            self.capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                self.width
            )

            self.capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                self.height
            )

            self.capture.set(
                cv2.CAP_PROP_FPS,
                self.fps
            )

        self.frame_id = 0

        print(
            f"Camera started: {self.camera_id}"
        )

    def read(self) -> Optional[CameraFrame]:
        if self.capture is None:
            raise RuntimeError(
                "Camera has not been started."
            )

        success, image = self.capture.read()

        if not success or image is None:
            return None

        self.frame_id += 1

        return CameraFrame(
            camera_id=self.camera_id,
            timestamp=time.time(),
            frame_id=self.frame_id,
            image=image
        )

    def stop(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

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


class RosCamera:
    """Subscribe to the active Baxter camera without changing its settings."""

    def __init__(self, config):
        self.config = config
        self.capture = None
        self.frame_id = 0
        self.last_stamp = None
        self.min_clock_offset = float("inf")

    def start(self):
        from clanka_perception.ros_camera import connect_image_stream

        config = self.config
        self.capture = connect_image_stream(
            config["robot"], config["hostname"], config["port"], config["source"]
        )
        self.last_stamp = None
        self.min_clock_offset = float("inf")

    def read(self):
        stamp, optical_frame, arrived_at, image = self.capture.read()
        config = self.config
        if (image.shape[:2] != (config["height"], config["width"])
                or optical_frame.strip("/") != config["optical_frame_id"].strip("/")):
            raise ValueError("Baxter camera frame or resolution differs from its configured mode")
        if stamp == (0, 0) or self.last_stamp is not None and stamp <= self.last_stamp:
            return None
        self.last_stamp = stamp
        # ROS stamps belong to Baxter's clock. Use local arrival for API age
        # and the lowest observed clock offset to detect backed-up frames.
        offset = arrived_at - (stamp[0] + stamp[1] * 1e-9)
        self.min_clock_offset = min(offset, self.min_clock_offset)
        received_at = arrived_at - (offset - self.min_clock_offset)
        self.frame_id += 1
        return CameraFrame(config["id"], received_at, self.frame_id, image, stamp, optical_frame)

    def stop(self):
        if self.capture is not None:
            self.capture.close()
            self.capture = None
