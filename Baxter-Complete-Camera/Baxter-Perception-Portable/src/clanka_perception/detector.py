import numpy as np
import torch

from ultralytics import YOLOWorld

from clanka_perception.schemas import Detection


class ObjectDetector:

    def __init__(
        self,
        model_path: str = "yolov8s-worldv2.pt",
        classes: list[str] | None = None,
        label_map: dict[str, str] | None = None,
        confidence: float = 0.25,
        iou: float = 0.45,
        image_size: int = 640,
        device: str = "auto",
        ignore_classes: list[str] | None = None,
    ):
        self.model_path = model_path

        self.classes = (
            classes
            if classes is not None
            else ["soda can", "paper cup"]
        )

        self.label_map = (
            label_map
            if label_map is not None
            else {
                "soda can": "soda_can",
                "paper cup": "cup"
            }
        )

        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.ignore_classes = frozenset(ignore_classes or ())
        canonical = [self.label_map.get(label, label) for label in self.classes]
        self.agnostic_nms = bool(self.ignore_classes) or len(set(canonical)) != len(canonical)

        if device == "auto":
            self.device = (
                "cuda:0"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            self.device = device

        print(f"Loading model: {self.model_path}")
        print(f"Inference device: {self.device}")

        self.model = YOLOWorld(
            self.model_path
        )

        self.model.to(self.device)

        self.model.set_classes(
            self.classes
        )

        print(f"Target classes: {self.classes}")
        print("Object detector ready.")

    @classmethod
    def from_config(cls, config):
        return cls(
            model_path=config["model"], classes=config["classes"],
            label_map=config["label_map"], confidence=config["confidence"],
            iou=config["iou"], image_size=config["image_size"], device=config["device"],
            ignore_classes=config.get("ignore_classes"),
        )

    def detect(
        self,
        image: np.ndarray
    ) -> list[Detection]:

        results = self.model.predict(
            source=image,
            conf=self.confidence,
            iou=self.iou,
            agnostic_nms=self.agnostic_nms,
            imgsz=self.image_size,
            device=self.device,
            verbose=False
        )

        detections = []

        if not results:
            return detections

        result = results[0]

        if result.boxes is None:
            return detections

        boxes = result.boxes

        coordinates = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()

        for bbox, score, class_id in zip(
            coordinates,
            scores,
            class_ids
        ):
            class_id = int(class_id)

            raw_label = str(
                result.names[class_id]
            )

            # Let similar containers compete during NMS without emitting them.
            if raw_label in self.ignore_classes:
                continue

            label = self.label_map.get(
                raw_label,
                raw_label
            )

            detection = Detection(
                label=label,
                raw_label=raw_label,
                confidence=float(score),
                bbox_xyxy=tuple(
                    float(value)
                    for value in bbox
                )
            )

            detections.append(detection)

        detections.sort(
            key=lambda item: item.confidence,
            reverse=True
        )

        return detections
