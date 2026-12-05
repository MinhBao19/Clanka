"""Frame sources: ABC plus synthetic and webcam implementations."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from .renderer import SyntheticScene
from .types import CameraIntrinsics, Frame


class CameraSource(ABC):
    """Abstract camera frame source."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> Frame | None:
        """Return the next Frame, or None when the source is exhausted."""

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class SyntheticCameraSource(CameraSource):
    """Renders frames of a :class:`SyntheticScene` from a moving camera.

    ``camera_trajectory`` is a callable ``frame_index -> 4x4`` camera pose
    (camera-from-world). If omitted, the fixed ``camera_pose`` is used for
    every frame.
    """

    def __init__(
        self,
        scene: SyntheticScene,
        camera_pose: np.ndarray | None = None,
        camera_trajectory=None,
        intrinsics: CameraIntrinsics | None = None,
        n_frames: int | None = None,
    ):
        self.scene = scene
        self.camera_pose = np.eye(4) if camera_pose is None else camera_pose
        self.camera_trajectory = camera_trajectory
        self.intrinsics = (
            intrinsics if intrinsics is not None else scene.intrinsics
        )
        self.n_frames = n_frames
        self._frame_id = 0
        self._t0 = None

    def open(self) -> None:
        self._frame_id = 0
        self._t0 = time.time_ns()

    def read(self) -> Frame | None:
        if self.n_frames is not None and self._frame_id >= self.n_frames:
            return None
        if self.camera_trajectory is not None:
            pose = np.asarray(
                self.camera_trajectory(self._frame_id), dtype=np.float64
            )
        else:
            pose = self.camera_pose
        image, ground_truth = self.scene.render(pose)
        mesh_sizes_m = {}
        for obj in self.scene.objects:
            size = ground_truth[obj.object_id].size_m
            if size is not None:
                mesh_sizes_m[obj.marker_id] = size
        frame = Frame(
            image=image,
            timestamp_ns=time.time_ns(),
            frame_id=self._frame_id,
            intrinsics=self.intrinsics,
            mesh_sizes_m=mesh_sizes_m,
        )
        self._frame_id += 1
        return frame

    def close(self) -> None:
        pass


class WebcamCameraSource(CameraSource):
    """Live webcam capture via cv2.VideoCapture (V4L2 backend).

    Raises a clear RuntimeError on this machine when no camera device
    exists (tested behaviour: no /dev/video* -> open fails).
    """

    def __init__(
        self,
        index: int = 0,
        intrinsics: CameraIntrinsics | None = None,
    ):
        self.index = index
        self.intrinsics = intrinsics or CameraIntrinsics(
            width=640, height=480, fx=550.0, fy=550.0, cx=320.0, cy=240.0
        )
        self._cap = None
        self._frame_id = 0

    def open(self) -> None:
        import cv2  # local import; keeps module importable without display

        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"cannot open webcam index {self.index}: "
                "no V4L2 device available (is /dev/video{index} present?)"
            )
        self._cap = cap
        self._frame_id = 0

    def read(self) -> Frame | None:
        if self._cap is None:
            raise RuntimeError("webcam not opened; call open() first")
        ok, image = self._cap.read()
        if not ok:
            return None
        frame = Frame(
            image=image,
            timestamp_ns=time.time_ns(),
            frame_id=self._frame_id,
            intrinsics=self.intrinsics,
        )
        self._frame_id += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
