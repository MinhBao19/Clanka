"""ArUco-based object detection."""
from __future__ import annotations

import cv2
import numpy as np

from .renderer import MARKER_DICT
from .types import Detection

DEFAULT_MARKER_CLASSES = {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}


class ArucoDetector:
    """Detects ArUco markers and emits Detections.

    Uses the modern cv2.aruco.ArucoDetector API with the DICT_6X6_50
    dictionary. Corner processing is vectorised numpy.
    """

    def __init__(
        self,
        marker_classes: dict | None = None,
        detector_params: cv2.aruco.DetectorParameters | None = None,
    ):
        self.marker_classes = dict(marker_classes or DEFAULT_MARKER_CLASSES)
        adict = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
        self.detector = cv2.aruco.ArucoDetector(
            adict, detector_params or cv2.aruco.DetectorParameters()
        )

    def class_of(self, marker_id: int) -> str:
        return self.marker_classes.get(int(marker_id), f"obj{marker_id}")

    def detect(self, image: np.ndarray) -> list:
        """Detect all markers in a BGR image; returns list[Detection]."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = self.detector.detectMarkers(gray)
        out: list = []
        if ids is None or len(ids) == 0:
            return out
        ids = ids.ravel()
        for marker_id, quad in zip(ids, corners):
            quad = np.asarray(quad, dtype=np.float64).reshape(4, 2)
            # ArUco corner order: TL, TR, BR, BL.
            x0, y0 = quad.min(axis=0)
            x1, y1 = quad.max(axis=0)
            obj_class = self.class_of(marker_id)
            object_id = f"{obj_class}_{int(marker_id)}"
            mask = np.zeros(gray.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
            out.append(
                Detection(
                    object_id=object_id,
                    object_class=obj_class,
                    bbox_xyxy=(int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))),
                    mask=mask,
                    confidence=1.0,
                )
            )
        return out

    # convenient alias used by the pipeline
    def detect_frame(self, frame) -> list:
        return self.detect(frame.image)
