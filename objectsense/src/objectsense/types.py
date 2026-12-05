"""Core data types for the objectsense perception pipeline.

Coordinate frame convention (camera frame) follows OpenCV:
    +X right, +Y down, +Z forward (into the scene).
Positions are in metres, quaternions are (x, y, z, w) scipy/Rerun order,
rotations are 3x3 SO(3) matrices, timestamps are integer nanoseconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np
from scipy.spatial.transform import Rotation

SizeMeters = tuple[float, float, float]  # full object-local x, y, z extents


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...] = ()

    @property
    def matrix(self) -> np.ndarray:
        """3x3 intrinsic matrix K."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class Frame:
    """A single camera frame: HxWx3 BGR uint8 image plus metadata."""

    image: np.ndarray
    timestamp_ns: int
    frame_id: int
    intrinsics: CameraIntrinsics
    depth: Optional[np.ndarray] = None  # HxW float32 metres, if available
    mesh_sizes_m: Mapping[int, SizeMeters] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Detection:
    """2D detection of an object in an image (pixel space)."""

    object_id: str
    object_class: str
    bbox_xyxy: tuple[int, int, int, int]  # left, top, right, bottom (px)
    mask: Optional[np.ndarray] = None  # HxW uint8, 255 = object
    confidence: float = 1.0
    size_m: SizeMeters | None = None
    size_source: str | None = None

    @property
    def center_px(self) -> tuple[float, float]:
        left, top, right, bottom = self.bbox_xyxy
        return ((left + right) / 2.0, (top + bottom) / 2.0)

    @property
    def diagonal_px(self) -> float:
        left, top, right, bottom = self.bbox_xyxy
        return float(np.hypot(right - left, bottom - top))


@dataclass(frozen=True, slots=True)
class ObjectPose:
    """6-DOF pose of an object in the camera frame (OpenCV convention)."""

    object_id: str
    object_class: str
    position: np.ndarray  # (3,) metres, camera frame
    rotation: np.ndarray  # 3x3 SO(3), camera frame
    confidence: float = 1.0
    source: str = "pnp"
    status: str = "ok"
    size_m: SizeMeters | None = None
    size_source: str | None = None

    @property
    def matrix(self) -> np.ndarray:
        """4x4 homogeneous transformation matrix."""
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = self.rotation
        t[:3, 3] = self.position
        return t

    @property
    def quaternion_xyzw(self) -> np.ndarray:
        """Unit quaternion (x, y, z, w) via scipy Rotation."""
        return Rotation.from_matrix(self.rotation).as_quat()


@dataclass(frozen=True, slots=True)
class PerceptionResult:
    """Perception output for one frame: detections matched 1:1 with poses."""

    frame_id: int
    timestamp_ns: int
    detections: tuple[Detection, ...] = ()
    poses: tuple[ObjectPose, ...] = ()
    extras: dict = field(default_factory=dict)  # non-frozen escape hatch

    def scene_snapshot(self) -> dict:
        """Return a JSON-ready scene whose transforms are in the camera frame."""
        return {
            "frame_id": "camera",
            "frame_index": self.frame_id,
            "timestamp_ns": self.timestamp_ns,
            "objects": [
                {
                    "object_id": pose.object_id,
                    "tag": pose.object_class,
                    "transform": pose.matrix.tolist(),
                    "size_m": list(pose.size_m) if pose.size_m is not None else None,
                    "size_source": pose.size_source,
                }
                for pose in self.poses
            ],
        }

    @property
    def object_ids(self) -> tuple[str, ...]:
        ids_d = [d.object_id for d in self.detections]
        ids_p = [p.object_id for p in self.poses]
        if ids_d != ids_p:
            raise ValueError(
                f"detections and poses are not 1:1: {ids_d} vs {ids_p}"
            )
        return tuple(ids_d)
