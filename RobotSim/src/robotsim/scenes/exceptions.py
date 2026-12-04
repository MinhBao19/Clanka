class SceneError(RuntimeError):
    """Base exception for scene-related operations."""


class SceneValidationError(SceneError):
    """Scene definition is invalid."""


class SceneBuildError(SceneError):
    """Scene could not be compiled into a physics model."""
