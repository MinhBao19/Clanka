"""Check ambiguous YOLO boxes against cup, can and lookalike appearances."""

from math import ceil

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics.nn.text_model import CLIP

from .schemas import Detection


# Compare the best description of each kind. Adding a can description should
# not give cans extra votes over cups or lookalikes.
DESCRIPTIONS = {
    "cup": ("a disposable paper drinking cup", "a plain white paper coffee cup",
            "a paper soda fountain cup with a lid"),
    "soda_can": ("an aluminum soda can", "a red Coca-Cola can", "an energy drink can"),
    "glass": ("a drinking glass", "a glass of cola"),
    "bottle": ("a plastic soda bottle", "a glass Coca-Cola bottle"),
    "mug": ("a ceramic mug with a handle",),
    "other": ("a human hand", "clothes and a room", "a miscellaneous object on a table",
              "a red cardboard box"),
}


def _overlaps(a, b, *, containment=False):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    if min(area_a, area_b) <= 0:
        return False
    if containment and intersection >= .65 * min(area_a, area_b):
        return True
    return intersection >= .5 * (area_a + area_b - intersection)


def _crop(image, box):
    x, y, right, bottom = box
    h, w = image.shape[:2]
    dx, dy = .05 * (right - x), .05 * (bottom - y)
    region = image[max(0, int(y - dy)):min(h, ceil(bottom + dy)),
                   max(0, int(x - dx)):min(w, ceil(right + dx))]
    # Letterbox the object itself. Adjacent logos must not vote on this box.
    side = max(region.shape[:2])
    dh, dw = side - region.shape[0], side - region.shape[1]
    if dh or dw:
        region = cv2.copyMakeBorder(region, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2,
                                    cv2.BORDER_CONSTANT, value=(104, 116, 123))
    return Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))


def _red_region(image, detections):
    """Pick one unresolved red region for a localized detector pass."""
    h, w = image.shape[:2]
    scale = min(1., 640 / max(h, w))
    view = image
    if scale < 1:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        view = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.split(cv2.cvtColor(view, cv2.COLOR_BGR2HSV))
    mask = (((hue <= 12) | (hue >= 166)) & (saturation > 85) & (value > 45)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    sx, sy = w / view.shape[1], h / view.shape[0]
    best, best_area = None, 0
    for x, y, width, height, area in stats[1:]:
        if not (8 <= height <= 162 and 4 <= width <= 100 and .24 <= width / height <= 1.15):
            continue
        if area <= best_area or area < max(22, .23 * width * height):
            continue
        box = (x * sx, y * sy, (x + width) * sx, (y + height) * sy)
        if not any(_overlaps(box, d.bbox_xyxy, containment=True) for d in detections):
            best, best_area = box, area
    return best


class CupCanVerifier:
    proposal_floor = 0.01
    max_crops = 3

    def __init__(self, device, can_ids):
        self.can_ids = frozenset(can_ids)
        # YOLO-World already downloads these weights to its CLIP cache. Keep
        # only the visual encoder and the precomputed text vectors for live use.
        clip = CLIP("ViT-B/32", device)
        prompts = [p for descriptions in DESCRIPTIONS.values() for p in descriptions]
        self.text = clip.encode_text(clip.tokenize(prompts))
        self.visual = clip.model.visual
        self.dtype = clip.model.dtype
        self.preprocess = clip.image_preprocess

    @torch.inference_mode()
    def classify(self, image, boxes):
        batch = torch.stack([self.preprocess(_crop(image, box)) for box in boxes])
        features = self.visual(batch.to(self.text.device, self.dtype)).float()
        scores = torch.nn.functional.normalize(features) @ self.text.T
        groups = scores.split([len(v) for v in DESCRIPTIONS.values()], dim=1)
        by_kind = torch.stack([g.amax(1) for g in groups], dim=1)
        confidence, idx = (100 * by_kind).softmax(dim=1).max(dim=1)
        kinds = list(DESCRIPTIONS)
        return [(kinds[i], p) for i, p in zip(idx.tolist(), confidence.tolist())]

    def find_red_can(self, image, detections, predict, confidence):
        box = _red_region(image, detections)
        if box is None:
            return None
        x, y, right, bottom = box
        h, w = image.shape[:2]
        side = min(h, w, max(80, ceil(3 * max(right - x, bottom - y))))
        left = max(0, min(w - side, round((x + right - side) / 2)))
        top = max(0, min(h - side, round((y + bottom - side) / 2)))
        local = predict(image[top:top + side, left:left + side], 256)
        if local is None:
            return None
        # Use the all-class winner, so cups, bottles and glasses can veto red logos.
        for a, b, c, d, score, cls, _, _ in local.container_proposals.tolist():
            bounds = (left + a, top + b, left + c, top + d)
            if int(cls) in self.can_ids and score >= max(confidence, .35) and _overlaps(box, bounds):
                if not any(_overlaps(bounds, det.bbox_xyxy, containment=True) for det in detections):
                    return Detection("soda_can", local.names[int(cls)], score, bounds)
        return None

    def refine(self, image, detections, proposals, confidence):
        candidates = []
        h, w = image.shape[:2]
        for x, y, right, bottom, score, cls, cup_score, can_score in proposals.tolist():
            box = (x, y, right, bottom)
            if min(right - x, bottom - y) < 5:
                continue
            nearby = [d for d in detections if _overlaps(box, d.bbox_xyxy, containment=True)]
            if not nearby and (x < 1 or y < 1 or right > w - 1 or bottom > h - 1):
                continue
            has_cup = any(d.label == "cup" for d in nearby)
            # Revisit a can/ignored lookalike only with a plausible YOLO cup
            # score. A weak can must itself have won against all the lookalikes.
            check_cup = cup_score >= max(.015, .15 * score) and (
                not has_cup or any(d.label == "soda_can" for d in nearby))
            if nearby and score > .75 and cup_score < .5 * score:
                check_cup = False
            # A logo can give CLIP a very high can score on a branded paper
            # cup. Require independent full-frame can evidence before promotion.
            check_can = not nearby and int(cls) in self.can_ids and .20 * confidence <= can_score <= confidence
            if check_cup or check_can:
                candidates.append((box, check_cup, check_can))
                if len(candidates) == self.max_crops:
                    break
        if not candidates:
            return detections

        result = list(detections)
        votes = self.classify(image, [box for box, _, _ in candidates])
        for (box, check_cup, check_can), (label, score) in zip(candidates, votes):
            nearby = [d for d in result if _overlaps(box, d.bbox_xyxy, containment=True)]
            if label == "cup" and check_cup and score >= max(confidence, .80):
                matches = [d for d in nearby if d.label == "soda_can" and _overlaps(box, d.bbox_xyxy)]
                if nearby and not matches:
                    continue
                result = [d for d in result if d not in matches]
                if not any(d.label == "cup" for d in nearby):
                    bounds = matches[0].bbox_xyxy if matches else box
                    result.append(Detection("cup", "paper cup", score, bounds))
            elif label == "soda_can" and check_can and score >= max(confidence, .95) and not nearby:
                result.append(Detection("soda_can", "soda can", score, box))
        return result
