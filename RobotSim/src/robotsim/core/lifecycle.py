from enum import Enum


class SimulationStatus(str, Enum):

    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    FAILED = "failed"
    CLOSED = "closed"


class SimulationMode(str, Enum):

    REALTIME = "realtime"
    ACCELERATED = "accelerated"
    FIXED_STEP = "fixed_step"


class SimulationError(RuntimeError):
    """Base exception for simulation errors."""


class LifecycleError(SimulationError):
    """Raised when an invalid lifecycle operation is requested."""
