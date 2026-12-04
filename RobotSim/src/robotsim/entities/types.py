from enum import Enum


class EntityType(str, Enum):
    """Supported simulation entity categories."""

    ROBOT = "robot"
    OBJECT = "object"
    ENVIRONMENT = "environment"
    SENSOR = "sensor"
    LIGHT = "light"
    CAMERA = "camera"
    FRAME = "frame"
