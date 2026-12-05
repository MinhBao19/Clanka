from dataclasses import dataclass, asdict


@dataclass
class Detection:
    label: str
    raw_label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    @property
    def center_px(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy

        return (
            (x1 + x2) / 2,
            (y1 + y2) / 2
        )

    @property
    def width_px(self) -> float:
        x1, _, x2, _ = self.bbox_xyxy
        return x2 - x1

    @property
    def height_px(self) -> float:
        _, y1, _, y2 = self.bbox_xyxy
        return y2 - y1

    @property
    def bottom_center_px(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox_xyxy

        return (
            (x1 + x2) / 2,
            y2
        )

    def to_dict(self) -> dict:
        data = asdict(self)

        data["center_px"] = self.center_px
        data["width_px"] = self.width_px
        data["height_px"] = self.height_px
        data["bottom_center_px"] = self.bottom_center_px

        return data


@dataclass
class SceneObservation:
    camera_id: str
    timestamp: float
    frame_id: int
    image_width: int
    image_height: int
    detections: list[Detection]

    def to_dict(self) -> dict:
        return {
            "schema_version": "0.1",
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "image_size": [
                self.image_width,
                self.image_height
            ],
            "coordinate_frame": "image",
            "units": "pixels",
            "position_valid": False,
            "objects": [
                detection.to_dict()
                for detection in self.detections
            ]
        }