"""Validate metric observations and translate them into planner input."""

from math import isfinite
import re

LABEL_MAP = {
    "soda_can": ("can", "Soda can"),
    "can": ("can", "Can"),
    "cup": ("cup", "Cup"),
}
BASE_FRAMES = {"baxter_base", "base"}
MAX_OBSERVATION_AGE_S = 2.0


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _age(timestamp, now):
    return now - timestamp if _finite(timestamp) else float("inf")


def require_live_scene(scene, now):
    if not isinstance(scene, dict) or scene.get("source") != "live" or scene.get("simulated") is not False:
        raise ValueError("Expected a live perception scene")
    if not -0.25 <= _age(scene.get("timestamp"), now) <= MAX_OBSERVATION_AGE_S:
        raise ValueError("Perception scene is stale or future-dated")
    if not isinstance(scene.get("objects"), list):
        raise ValueError("Invalid perception object list")


def metric_objects(scene, now=None):
    """Yield fresh, well-formed measurements in the frame declared by the scene."""
    seen = set()
    for obj in scene["objects"]:
        if not isinstance(obj, dict) or obj.get("position_valid") is not True or not obj.get("visible", True):
            continue
        object_id, label = obj.get("id"), obj.get("label")
        if (not isinstance(object_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", object_id)
                or object_id in seen or not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", label)):
            continue
        frame = obj.get("coordinate_frame", scene.get("coordinate_frame"))
        if frame != scene.get("coordinate_frame"):
            continue
        if now is not None and not -0.25 <= _age(obj.get("timestamp", scene.get("timestamp")), now) <= MAX_OBSERVATION_AGE_S:
            continue
        center = obj.get("center_position_m")
        dimensions = obj.get("dimensions")
        if not isinstance(center, (list, tuple)) or len(center) != 3 or not all(map(_finite, center)):
            continue
        if not isinstance(dimensions, dict):
            continue
        diameter, height = dimensions.get("diameter_m"), dimensions.get("height_m")
        if any(not _finite(x) or x <= 0 for x in (diameter, height)):
            continue
        seen.add(object_id)
        yield object_id, label, center, [diameter, diameter, height]


def to_reasoning_scene(scene, *, now=None):
    if not isinstance(scene.get("coordinate_frame"), str) or scene["coordinate_frame"] not in BASE_FRAMES:
        raise ValueError("Reasoning requires perception positions in Baxter's base frame")
    objects = []
    for object_id, label, (x, y, z), size in metric_objects(scene, now):
        tag, display_label = LABEL_MAP.get(label, (label, label.replace("_", " ")))
        objects.append({
            "object_id": object_id,
            "tag": tag,
            "display_label": display_label,
            "transform": [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y],
                          [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]],
            "size_m": size,
            "size_source": "configured_dimensions",
        })
    return {"frame_id": "base", "objects": objects, "execution_allowed": False}
