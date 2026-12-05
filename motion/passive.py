"""The shared allowlist and data format for captured Baxter primitives."""

import json
from functools import cache
from pathlib import Path


CATALOG = Path(__file__).with_name("passive_actions.json")
PRIMITIVES = {
    "reach": ("right", "Reach with the right arm, in free space or toward a scene object."),
    "reach_left": ("left", "Reach with the left arm, in free space or toward a scene object."),
    "tilt_right": ("right", "Tilt the right wrist, in free space or near a scene object."),
    "tilt_left": ("left", "Tilt the left wrist, in free space or near a scene object."),
    "press_right": ("right", "Make a press motion with the right arm, optionally at a scene object."),
}


@cache
def clips():
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    primitives = catalog.get("primitives", {})
    if (catalog.get("schema_version") != 1 or set(primitives) != PRIMITIVES.keys()
            or any(not isinstance(episodes, list) or not episodes for episodes in primitives.values())):
        raise ValueError("Invalid passive-action catalog")
    return primitives
