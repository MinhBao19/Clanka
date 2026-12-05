from dataclasses import dataclass, asdict
import math
import cv2
import numpy as np

from clanka_perception.schemas import Detection


@dataclass
class DepthEstimate:
    depth_m: float | None = None
    distance_m: float | None = None

    camera_position_m: tuple[
        float, float, float
    ] | None = None

    method: str = "known_object_height"
    valid: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class GeometricDepthEstimator:

    def __init__(
        self,
        focal_length_px: float,
        calibration_width: int,
        calibration_height: int,
        objects: dict,
        min_bbox_height_px: int = 30,
        min_depth_m: float = 0.15,
        max_depth_m: float = 2.0,
        fx=None,
        cx=None,
        cy=None,
        distortion=(),
    ):
        fy = focal_length_px
        fx = fy if fx is None else fx
        cx = calibration_width / 2 if cx is None else cx
        cy = calibration_height / 2 if cy is None else cy
        if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
            raise ValueError(
                "Calibrate the camera focal length first."
            )

        self.camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        self.distortion = np.asarray(distortion, dtype=float)
        if (self.distortion.ndim != 1 or self.distortion.size not in (0, 4, 5, 8, 12, 14)
                or not np.isfinite(self.distortion).all()):
            raise ValueError("Invalid camera distortion coefficients")
        self.calibration_width = calibration_width
        self.calibration_height = calibration_height

        self.objects = objects
        self.min_bbox_height_px = min_bbox_height_px
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

    def estimate(
        self,
        detection: Detection,
        image_width: int,
        image_height: int,
        up_camera=(0.0, -1.0, 0.0),
    ) -> DepthEstimate:

        if (
            image_width != self.calibration_width
            or image_height != self.calibration_height
        ):
            return DepthEstimate(
                reason="Camera resolution changed"
            )

        dimensions = self.objects.get(
            detection.label
        )

        if dimensions is None:
            return DepthEstimate(
                reason="Unknown object dimensions"
            )

        actual_height = dimensions.get("height_m")

        if not actual_height or not math.isfinite(actual_height) or actual_height <= 0:
            return DepthEstimate(
                reason="Invalid object height"
            )

        bbox_height = detection.height_px

        if bbox_height < self.min_bbox_height_px:
            return DepthEstimate(
                reason="Bounding box too small"
            )

        x1, y1, x2, y2 = detection.bbox_xyxy

        # Reject objects cut off by image boundaries.
        if (
            x1 <= 2
            or y1 <= 2
            or x2 >= image_width - 2
            or y2 >= image_height - 2
            or x2 <= x1
            or not np.isfinite(detection.bbox_xyxy).all()
        ):
            return DepthEstimate(
                reason="Object may be truncated"
            )

        u, _ = detection.center_px
        top, bottom = cv2.undistortPoints(
            np.array([[[u, y1]], [[u, y2]]]), self.camera_matrix, self.distortion
        ).reshape(2, 2)
        vertical_span = top[1] - bottom[1]
        if abs(vertical_span) < 1e-8:
            return DepthEstimate(reason="Degenerate undistorted bounding box")
        # Solve the perspective projection of an upright segment. Its top and
        # bottom can have different optical depths when the camera is pitched.
        half_depth = actual_height * up_camera[2] / 2
        z = (actual_height * up_camera[1] - half_depth * (top[1] + bottom[1])) / vertical_span

        if not self.min_depth_m <= z <= self.max_depth_m:
            return DepthEstimate(
                reason="Outside configured depth range"
            )

        x, y = (top * (z + half_depth) + bottom * (z - half_depth)) / 2

        distance = math.sqrt(
            x * x + y * y + z * z
        )

        return DepthEstimate(
            depth_m=float(z),
            distance_m=distance,
            camera_position_m=(float(x), float(y), float(z)),
            valid=True
        )
