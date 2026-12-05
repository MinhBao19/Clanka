"""ArUco-based object detection."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import cv2
import cv2.aruco as aruco_mod
import numpy as np

from .renderer import MARKER_DICT
from .types import Detection, Frame, SizeMeters

DEFAULT_CLASS_MAP: Mapping[int, str] = {0: "can", 1: "cup"}


class ArucoDetector:
    """Detects ArUco markers and turns them into object Detections.

    ``object_id`` is ``f"{object_class}_{marker_id}"``. Corner processing is
    vectorised (all markers stacked into one (N, 4, 2) array).
    """

    def __init__(
        self,
        dictionary: int = MARKER_DICT,
        marker_classes: Mapping[int, str] | Callable[[int], str] | None = None,
        detector_params=None,
        *,
        marker_sizes_m: Mapping[int, Sequence[float]] | None = None,
    ):
        self._dict = aruco_mod.getPredefinedDictionary(dictionary)
        params = (
            detector_params
            if detector_params is not None
            else aruco_mod.DetectorParameters()
        )
        self._detector = aruco_mod.ArucoDetector(self._dict, params)
        self.marker_classes = marker_classes or DEFAULT_CLASS_MAP
        self.marker_sizes_m: dict[int, SizeMeters] = {}
        for marker_id, dimensions in (marker_sizes_m or {}).items():
            extents = np.asarray(dimensions, dtype=np.float64)
            if extents.shape != (3,) or not np.all(np.isfinite(extents) & (extents > 0)):
                raise ValueError(f"marker {marker_id}: expected three positive, finite sizes in metres")
            size_x, size_y, size_z = extents.tolist()
            self.marker_sizes_m[marker_id] = (size_x, size_y, size_z)

    def _class_of(self, marker_id: int) -> str:
        if callable(self.marker_classes):
            return self.marker_classes(marker_id)
        return self.marker_classes.get(marker_id, f"marker_{marker_id}")

    def detect(self, frame: Frame) -> list[Detection]:
        """Detect all markers in ``frame``; one Detection per marker."""
        corners, ids, _rejected = self._detector.detectMarkers(frame.image)
        if ids is None or len(ids) == 0:
            return []

        corners_arr = np.concatenate(corners, axis=0).reshape(len(ids), 4, 2)

        detections: list[Detection] = []
        h, w = frame.image.shape[:2]
        for marker, quad in zip(ids.ravel(), corners_arr):
            marker_id = int(marker)
            object_class = self._class_of(marker_id)
            object_id = f"{object_class}_{marker_id}"
            size_m = frame.mesh_sizes_m.get(marker_id)
            if size_m is not None:
                size_source = "mesh_bounds"
            else:
                size_m = self.marker_sizes_m.get(marker_id)
                size_source = "calibrated_model" if size_m is not None else None

            # bbox: enclosing axis-aligned box of the corner quad (px, int)
            xyxy = (
                float(quad[:, 0].min()),
                float(quad[:, 1].min()),
                float(quad[:, 0].max()),
                float(quad[:, 1].max()),
            )
            bbox = tuple(int(round(v)) for v in xyxy)

            # mask: filled quad
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)

            detections.append(
                Detection(
                    object_id=object_id,
                    object_class=object_class,
                    bbox_xyxy=bbox,
                    mask=mask,
                    confidence=1.0,
                    size_m=size_m,
                    size_source=size_source,
                )
            )
        return detections

    @property
    def marker_corners(self):
        """Last raw detection result (OpenCV corners array), or None."""
        return getattr(self, "_last_corners", None)
