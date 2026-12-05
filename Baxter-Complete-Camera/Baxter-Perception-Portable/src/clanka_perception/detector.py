import numpy as np
import torch

from ultralytics import YOLOWorld
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import nms, ops

from clanka_perception.crop_verifier import CupCanVerifier
from clanka_perception.schemas import Detection


def _priority_predictor(primary, secondary, ignored, verify_can_ids=()):
    """Keep the original primary results and recover secondary boxes separately."""
    passes = [(primary, None), (secondary, secondary + ignored)]

    class PriorityPredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            raw = preds[0] if isinstance(preds, (list, tuple)) else preds
            iou = kwargs.pop("iou", self.args.iou)
            grouped = []
            proposals = []
            for visible_ids, candidates in passes:
                collect = bool(verify_can_ids) and candidates is None
                prediction = raw
                threshold = self.args.conf
                if collect:
                    # Carry the cup and can scores through NMS on the same anchor.
                    # Only the crop verifier sees proposals below the output threshold.
                    cup = raw[:, [4 + i for i in primary]].amax(1, keepdim=True)
                    can = raw[:, [4 + i for i in verify_can_ids]].amax(1, keepdim=True)
                    prediction = torch.cat((raw, cup, can), dim=1)
                    threshold = min(threshold, CupCanVerifier.proposal_floor)
                rows = nms.non_max_suppression(
                    prediction if collect else raw.clone(), threshold, iou,
                    nc=len(primary) + len(secondary) + len(ignored),
                    classes=candidates, agnostic=self.args.agnostic_nms, max_det=self.args.max_det,
                    end2end=getattr(self.model, "end2end", False),
                )
                if collect:
                    proposals = rows
                visible = []
                for row in rows:
                    labels = row[:, 5].long()
                    keep = torch.isin(labels, labels.new_tensor(visible_ids)) & (row[:, 4] > self.args.conf)
                    visible.append(row[keep, :6])
                grouped.append(visible)
            selected = [torch.cat(items)[:self.args.max_det] for items in zip(*grouped)]
            if not isinstance(orig_imgs, list):
                orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
            results = self.construct_results(selected, img, orig_imgs, **kwargs)
            for result, rows in zip(results, proposals):
                ops.scale_boxes(img.shape[2:], rows[:, :4], result.orig_shape)
                result.container_proposals = rows
            return results

    return PriorityPredictor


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
        primary_label: str | None = None,
        verify_cup_can_crops: bool = False,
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
        self.primary_label = primary_label
        canonical = [self.label_map.get(label, label) for label in self.classes]
        self.agnostic_nms = bool(self.ignore_classes) or len(set(canonical)) != len(canonical)
        self.predictor = None
        can_ids = []
        if self.primary_label is not None:
            ignored = [i for i, label in enumerate(self.classes) if label in self.ignore_classes]
            primary = [i for i, label in enumerate(canonical) if label == self.primary_label and i not in ignored]
            if not primary:
                raise ValueError(f"Primary detector label {self.primary_label!r} must map to an output class")
            secondary = [i for i in range(len(canonical)) if i not in primary and i not in ignored]
            if secondary:
                if verify_cup_can_crops and primary_label == "cup":
                    can_ids = [i for i in secondary if canonical[i] == "soda_can"]
                self.predictor = _priority_predictor(primary, secondary, ignored, can_ids)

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
        self.verifier = CupCanVerifier(self.device, can_ids) if can_ids else None

        print(f"Target classes: {self.classes}")
        print("Object detector ready.")

    @classmethod
    def from_config(cls, config):
        return cls(
            model_path=config["model"], classes=config["classes"],
            label_map=config["label_map"], confidence=config["confidence"],
            iou=config["iou"], image_size=config["image_size"], device=config["device"],
            ignore_classes=config.get("ignore_classes"),
            primary_label=config.get("primary_label"),
            verify_cup_can_crops=config.get("verify_cup_can_crops", False),
        )

    def _predict(self, image, size):
        results = self.model.predict(
            source=image,
            predictor=self.predictor,
            conf=self.confidence,
            iou=self.iou,
            agnostic_nms=self.agnostic_nms,
            imgsz=size,
            device=self.device,
            verbose=False
        )
        return results[0] if results else None

    def detect(self, image: np.ndarray) -> list[Detection]:
        result = self._predict(image, self.image_size)
        detections = []

        if result is None or result.boxes is None:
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

        if self.verifier is not None:
            additional = self.verifier.find_red_can(image, detections, self._predict, self.confidence)
            if additional is not None:
                detections.append(additional)
            detections = self.verifier.refine(image, detections, result.container_proposals, self.confidence)
        detections.sort(key=lambda item: (item.label != self.primary_label, -item.confidence))

        return detections
