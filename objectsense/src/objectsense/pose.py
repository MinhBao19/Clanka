"""PnP-based 6-DOF pose estimation from ArUco detections."""

from __future__ import annotations

from typing import Callable, Sequence

import cv2
import cv2.aruco as aruco_mod
import numpy as np

from .renderer import MARKER_DICT
from .types import Detection, Frame, ObjectPose

MarkerPointsFn = Callable[[int], np.ndarray]


class PnPPoseEstimator:
    """Estimates ObjectPose per detection via cv2.solvePnP.

    The estimator re-detects marker corners on the frame (a single vectorised
    detectMarkers pass inside ``estimate_frame``) because the 2D corner quad
    is required by PnP and is not part of the public ``Detection`` schema.

    ``marker_points_fn(marker_id)`` must return the marker's four 3D corners
    in the OBJECT frame, in ArUco order (TL, TR, BR, BL as seen by an
    observer looking at the marker face). A SyntheticScene provides this
    via ``scene.marker_corners_3d``.
    """

    def __init__(
        self,
        marker_points_fn: MarkerPointsFn,
        dictionary: int = MARKER_DICT,
        method: int | None = None,
        max_reproj_error_px: float = 10.0,
    ):
        self.marker_points_fn = marker_points_fn
        self._dict = aruco_mod.getPredefinedDictionary(dictionary)
        self._detector = aruco_mod.ArucoDetector(
            self._dict, aruco_mod.DetectorParameters()
        )
        if method is None:
            method = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
        self.method = method
        self.max_reproj_error_px = float(max_reproj_error_px)
        self._last_corners: dict[int, np.ndarray] = {}

    # -- internals -------------------------------------------------------------

    def _detect_quads(self, frame: Frame) -> dict[int, np.ndarray]:
        corners, ids, _ = self._detector.detectMarkers(frame.image)
        quads: dict[int, np.ndarray] = {}
        if ids is None or len(ids) == 0:
            return quads
        arr = np.concatenate(corners, axis=0).reshape(len(ids), 4, 2)
        for marker_id, quad in zip(ids.ravel(), arr):
            quads[int(marker_id)] = quad
        return quads

    def _object_id_to_marker_id(self, object_id: str) -> int:
        # object_id is "<class>_<marker_id>"
        return int(object_id.rsplit("_", 1)[1])

    def _solve(
        self,
        quad: np.ndarray,
        points_3d: np.ndarray,
        frame: Frame,
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None, float]:
        """Run solvePnP; returns (ok, rvec, tvec, mean_reproj_error_px)."""
        intr = frame.intrinsics
        dist = (
            np.asarray(intr.distortion, np.float64)
            if len(intr.distortion)
            else np.zeros(5)
        )
        ok, rvec, tvec = cv2.solvePnP(
            points_3d.astype(np.float64),
            quad.astype(np.float64),
            intr.matrix,
            dist,
            flags=self.method,
        )
        if not ok:
            return False, None, None, float("inf")

        # Reprojection error (vectorised).
        projected, _ = cv2.projectPoints(
            points_3d.astype(np.float64), rvec, tvec, intr.matrix, dist
        )
        projected = projected.reshape(-1, 2)
        err = np.linalg.norm(projected - quad, axis=1)
        return True, rvec, tvec, float(err.mean())

    # -- public API --------------------------------------------------------------

    def estimate(self, detection: Detection, frame: Frame) -> ObjectPose | None:
        """Estimate the pose for one detection; None on failure."""
        marker_id = self._object_id_to_marker_id(detection.object_id)
        quads = self._detect_quads(frame)
        quad = quads.get(marker_id)
        if quad is None:
            return None
        try:
            points_3d = np.asarray(self.marker_points_fn(marker_id), np.float64)
        except (KeyError, LookupError):
            return None
        ok, rvec, tvec, err = self._solve(quad, points_3d, frame)
        if not ok:
            return None
        rotation, _ = cv2.Rodrigues(rvec)
        position = tvec.ravel()
        confidence = 1.0 / (1.0 + err)  # 1 px mean error -> 0.5
        if err > self.max_reproj_error_px:
            confidence *= 0.25  # heavily penalised but still returned
        return ObjectPose(
            object_id=detection.object_id,
            object_class=detection.object_class,
            position=position,
            rotation=rotation,
            confidence=float(confidence),
            source="pnp",
            status="ok",
            size_m=detection.size_m,
            size_source=detection.size_source,
        )

    def estimate_frame(
        self, frame: Frame, detections: Sequence[Detection]
    ) -> list[ObjectPose | None]:
        """Estimate poses for all detections, preserving 1:1 input order.

        One detectMarkers pass total. Failures yield ``None`` placeholders so
        that ``result[i]`` always corresponds to ``detections[i]``.
        """
        quads = self._detect_quads(frame)
        results: list[ObjectPose | None] = []
        for det in detections:
            marker_id = self._object_id_to_marker_id(det.object_id)
            quad = quads.get(marker_id)
            if quad is None:
                results.append(None)
                continue
            try:
                points_3d = np.asarray(self.marker_points_fn(marker_id), np.float64)
            except (KeyError, LookupError):
                results.append(None)
                continue
            ok, rvec, tvec, err = self._solve(quad, points_3d, frame)
            if not ok:
                results.append(None)
                continue
            rotation, _ = cv2.Rodrigues(rvec)
            confidence = 1.0 / (1.0 + err)
            if err > self.max_reproj_error_px:
                confidence *= 0.25
            results.append(
                ObjectPose(
                    object_id=det.object_id,
                    object_class=det.object_class,
                    position=tvec.ravel(),
                    rotation=rotation,
                    confidence=float(confidence),
                    source="pnp",
                    status="ok",
                    size_m=det.size_m,
                    size_source=det.size_source,
                )
            )
        return results
