class RobotError(RuntimeError):
    """Base exception for robot operations."""


class RobotCommandError(ValueError):
    """Invalid robot command."""


class JointLimitError(RobotCommandError):
    """Requested joint position exceeds its limits."""


class ActuatorLimitError(RobotCommandError):
    """Requested actuator control exceeds its limits."""


class UnsupportedControlError(RobotCommandError):
    """Requested control operation is unsupported."""


class AmbiguousActuatorError(UnsupportedControlError):
    """Multiple actuators could satisfy a joint command."""