class EntityError(RuntimeError):
    """Base exception for entity-related operations."""


class EntityNotFoundError(EntityError):
    """Requested entity does not exist."""


class DuplicateEntityError(EntityError):
    """An entity identifier or name is already registered."""


class EntityTypeError(EntityError):
    """Entity does not have the requested type."""


class EntityValidationError(EntityError):
    """Entity definition is invalid."""
