"""6-DOF pose estimation via cv2.solvePnP on ArUco marker corners."""
from __future__ import annotations

import cv2
import numpy as np

from .renderer import MARKER_DICT
from .types import Detection, Frame, ObjectPose


class PnPPoseEstimator:
    """Estimates ObjectPose per Detection via cv2.solvePnP.

    The marker's 3D corner coordinates come from the known scene geometry:
    a square of half-size `marker_half` centred on the object's +Z face,
    corners ordered TL, TR, BR, BL in the object frame (matching ArUco's
    returned corner order for the face viewed from outside/+Z).
    """

    def __init__(
        self,
        marker_half: float,
        method: int = cv2.SOLVEPNP_SQPNP,
    ):
        self.marker_half = float(marker_half)
        self.method = method
        h = self.marker_half
        # Object-frame marker corners: TL, TR, BR, BL as seen from +Z.
        self.marker_corners_3d = np.array(
            [
                [-h, -h, 0.0],
                [h, -h, 0.0],
                [h, h, 0.0],
                [-h, h, 0.0],
            ],
            dtype=np.float64,
        )
        self._aruco = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(MARKER_DICT),
            cv2.aruco.DetectorParameters(),
        )

    def _find_quad(self, gray: np.ndarray, detection: Detection) -> np.ndarray | None:
        """Locate this detection's marker quad (4x2 px) in the grayscale image."""
        corners, ids, _ = self._aruco.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return None
        want = int(detection.object_id.rsplit("_", 1)[1])
        for mid, quad in zip(ids.ravel(), corners):
            if int(mid) == want:
                return np.asarray(quad, dtype=np.float64).reshape(4, 2)
        return None

    def _estimate_one(self, detection: Detection, frame: Frame) -> ObjectPose | None:
        image = frame.image
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        quad = self._find_quad(gray, detection)
        if quad is None:
            return None
        K = frame.intrinsics.matrix
        dist_coeffs = np.asarray(frame.intrinsics.distortion, dtype=np.float64).ravel()
        dist = dist_coeffs if dist_coeffs.size else None
        ok, rvec, tvec = cv2.solvePnP(
            self.marker_corners_3d, quad, K, dist, flags=self.method
        )
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        position = tvec.ravel()
        # Confidence: inverse mean reprojection error (pixels).
        proj, _ = cv2.projectPoints(self.marker_corners_3d, rvec, tvec, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - quad, axis=1)))
        confidence = float(1.0 / (1.0 + err)) if np.isfinite(err) else 0.0
        return ObjectPose(
            object_id=detection.object_id,
            object_class=detection.object_class,
            position=position,
            rotation=R,
            confidence=confidence,
            source="pnp",
        )

    def estimate(self, detection: Detection, frame: Frame) -> ObjectPose | None:
        """Estimate the pose of one detection; returns None on PnP failure."""
        return self._estimate_one(detection, frame)

    def estimate_frame(self, frame: Frame, detections: list) -> list:
        """Estimate poses for all detections, preserving 1:1 ordering.

        Returns a list of ObjectPose aligned index-for-index with
        `detections`. A failed estimation yields an ObjectPose with
        status='pnp_failed', zeroed pose, confidence 0 (never a silent drop).
        """
        out: list = []
        for d in detections:
            pose = self._estimate_one(d, frame)
            if pose is None:
                out.append(
                    ObjectPose(
                        object_id=d.object_id,
                        object_class=d.object_class,
                        position=np.zeros(3),
                        rotation=np.eye(3),
                        confidence=0.0,
                        source="pnp",
                        status="pnp_failed",
                    )
                )
            else:
                out.append(pose)
        return out
