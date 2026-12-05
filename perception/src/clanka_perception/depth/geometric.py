from dataclasses import dataclass, asdict
import math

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
        max_depth_m: float = 2.0
    ):
        if not focal_length_px or focal_length_px <= 0:
            raise ValueError(
                "Calibrate the camera focal length first."
            )

        self.focal_length_px = focal_length_px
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
        image_height: int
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

        if not actual_height or actual_height <= 0:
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
        ):
            return DepthEstimate(
                reason="Object may be truncated"
            )

        focal = self.focal_length_px

        # Approximate optical-axis depth.
        z = focal * actual_height / bbox_height

        if not self.min_depth_m <= z <= self.max_depth_m:
            return DepthEstimate(
                reason="Outside configured depth range"
            )

        # Approximate camera principal point.
        cx = image_width / 2
        cy = image_height / 2

        u, v = detection.center_px

        # Assume square pixels and fx approximately fy.
        x = (u - cx) * z / focal
        y = (v - cy) * z / focal

        distance = math.sqrt(
            x * x + y * y + z * z
        )

        return DepthEstimate(
            depth_m=z,
            distance_m=distance,
            camera_position_m=(x, y, z),
            valid=True
        )