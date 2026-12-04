class KinematicsError(RuntimeError):
    """Base exception for kinematics operations."""


class KinematicsValidationError(ValueError):
    """Invalid kinematics input."""


class UnknownFrameError(KinematicsValidationError):
    """The requested reference or target frame does not exist."""


class InvalidConfigurationError(KinematicsValidationError):
    """Invalid joint configuration."""


class UnsupportedKinematicsError(KinematicsError):
    """The backend does not support the requested operation."""
