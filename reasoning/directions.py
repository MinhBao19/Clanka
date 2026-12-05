"""Parse scene-frame directions and optional distances for relative moves."""

import re
from math import isfinite, sqrt


DEFAULT_DISTANCE_M = 0.05
DIAGONAL = 1 / sqrt(2)
DIRECTIONS = {
    "forward": (1, 0, 0), "back": (-1, 0, 0),
    "left": (0, 1, 0), "right": (0, -1, 0),
    "up": (0, 0, 1), "down": (0, 0, -1),
    "forward_left": (DIAGONAL, DIAGONAL, 0), "forward_right": (DIAGONAL, -DIAGONAL, 0),
    "back_left": (-DIAGONAL, DIAGONAL, 0), "back_right": (-DIAGONAL, -DIAGONAL, 0),
}

_ALIASES = {
    "forward": r"forwards?|\+\s*x", "back": r"back(?:wards?)?|-\s*x",
    "left": r"left(?:wards?)?|\+\s*y", "right": r"right(?:wards?)?|-\s*y",
    "up": r"up(?:wards?)?|\+\s*z", "down": r"down(?:wards?)?|-\s*z",
    "forward_left": r"forwards?[- ]left", "forward_right": r"forwards?[- ]right",
    "back_left": r"back(?:wards?)?[- ]left", "back_right": r"back(?:wards?)?[- ]right",
}
_UNITS = {
    r"mm|millimet(?:er|re)s?": 0.001,
    r"cm|centimet(?:er|re)s?": 0.01,
    r"m|met(?:er|re)s?": 1.,
    r"in|inch(?:es)?": 0.0254,
    r"ft|feet|foot": 0.3048,
}
_NUMBER = r"[+\-−]?(?:\d+(?:\.\d*)?|\.\d+)"
_UNIT = "(?:" + "|".join(_UNITS) + ")"
_MEASURE = rf"{_NUMBER}\s*{_UNIT}\b"
_LENGTH = re.compile(rf"(?<![\w.])({_NUMBER})\s*({_UNIT})\b", re.IGNORECASE)
_DIRECTION = "|".join(f"(?P<{key}>{pattern})" for key, pattern in _ALIASES.items())
_MOVE = re.compile(
    rf"(?:move|shift|nudge|translate)\s+(?P<source>.+?)"
    rf"(?:\s+(?:by\s+)?{_MEASURE}|\s+(?:a\s+(?:bit|little)|slightly))?"
    rf"\s+(?:(?:to|toward(?:s)?)\s+(?:the\s+)?)?(?:{_DIRECTION})"
    rf"(?:\s+(?:by\s+)?{_MEASURE})?",
    re.IGNORECASE,
)


def directional_move(command):
    match = _MOVE.fullmatch(command.rstrip(".!?").strip())
    if match is None:
        return None
    return match["source"], match.lastgroup


def distance_m(command):
    amounts = _LENGTH.findall(command)
    if not amounts:
        return DEFAULT_DISTANCE_M
    if len(amounts) != 1:
        return None
    number, unit = amounts[0]
    scale = next(scale for spelling, scale in _UNITS.items() if re.fullmatch(spelling, unit.lower()))
    distance = float(number.replace("−", "-")) * scale
    return distance if isfinite(distance) and distance > 0 else None
