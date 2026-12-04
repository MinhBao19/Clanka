class RenderingError(RuntimeError):
    """Base exception for rendering infrastructure."""


class RenderingMetadataError(RenderingError):
    """Failed to construct rendering metadata."""


class AssetError(RenderingError):
    """Failed to access or construct a visual asset."""


class AssetNotFoundError(AssetError):
    """Requested visual asset does not exist."""


class UnsupportedGeometryError(RenderingError):
    """Geometry type is not supported."""
