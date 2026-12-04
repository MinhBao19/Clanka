"""Camera sources: abstract interface, synthetic source, webcam wrapper."""
from __future__ import annotations

import abc
import time

import numpy as np

from .renderer import SyntheticScene, default_intrinsics
from .types import CameraIntrinsics, Frame, ObjectPose


class CameraSource(abc.ABC):
    """Abstract camera source."""

    @abc.abstractmethod
    def open(self) -> None:
        ...

    @abc.abstractmethod
    def read(self) -> Frame | None:
        """Return the next Frame, or None when the stream is exhausted."""
        ...

    @abc.abstractmethod
    def close(self) -> None:
        ...

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()


class SyntheticCameraSource(CameraSource):
    """Renders frames from a SyntheticScene at a fixed or moving camera pose."""

    def __init__(
        self,
        scene: SyntheticScene,
        camera_pose: np.ndarray | None = None,
        moving: bool = False,
        translation_speed: float = 0.01,  # m per frame along world +X
        noise_std: float = 1.0,
        fps: float = 30.0,
    ):
        self.scene = scene
        self.moving = moving
        self.speed = translation_speed
        self.noise_std = noise_std
        self.period = 1.0 / fps
        # Default camera: 0.5 m in front of the scene centre, looking along +Z.
        self.camera_pose = (
            camera_pose.copy() if camera_pose is not None else self._default_pose()
        )
        self._base_pose = self.camera_pose.copy()
        self._frame_id = 0
        self._t0 = None
        self._rng = np.random.default_rng(7)

    @staticmethod
    def _default_pose() -> np.ndarray:
        # Camera at y=-0.5 looking towards +Y (scene roughly at origin plane).
        T = np.eye(4)
        # Rotate camera axes: camera +Z should look along world +Y.
        # R columns = camera axes in world coords: X->world X, Y->world -Z, Z->world Y
        R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float).T
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
        T[:3, :3] = R
        T[:3, 3] = [0.0, -0.5, 0.0]
        return T

    def open(self) -> None:
        self._frame_id = 0
        self._t0 = time.time_ns()
        self.camera_pose = self._base_pose.copy()

    def read(self) -> Frame | None:
        if self.moving:
            self.camera_pose = self._base_pose.copy()
            self.camera_pose[0, 3] += self.speed * self._frame_id
        img, _gt = self.scene.render(
            self.camera_pose, noise_std=self.noise_std, rng=self._rng
        )
        ts = time.time_ns()
        frame = Frame(
            image=img,
            timestamp_ns=ts,
            frame_id=self._frame_id,
            intrinsics=self.scene.intr,
        )
        self._frame_id += 1
        time.sleep(self.period)
        return frame

    def close(self) -> None:
        pass


class WebcamCameraSource(CameraSource):
    """cv2.VideoCapture wrapper for a physical webcam."""

    def __init__(
        self,
        index: int = 0,
        intrinsics: CameraIntrinsics | None = None,
        fps: float = 30.0,
    ):
        self.index = index
        self.intr = intrinsics or default_intrinsics()
        self.fps = fps
        self.cap = None
        self._frame_id = 0

    def open(self) -> None:
        import cv2  # local import; keeps module importable without cv2 GUI bits

        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open webcam index {self.index}: no device present. "
                "Check that /dev/video* exists and the index is correct."
            )
        self._frame_id = 0

    def read(self) -> Frame | None:
        import time

        import cv2

        ok, img = self.cap.read()
        if not ok or img is None:
            return None
        frame = Frame(
            image=img,
            timestamp_ns=time.time_ns(),
            frame_id=self._frame_id,
            intrinsics=self.intr,
        )
        self._frame_id += 1
        time.sleep(1.0 / max(self.fps, 1e-6))
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
