from dataclasses import dataclass
from uuid import uuid4

from .assets import (
    AssetManifest,
    VisualAsset,
)

from .cache import (
    AssetCache,
    AssetCacheStatistics,
)

from .exceptions import AssetNotFoundError

from .metadata import RenderingMetadata

from .mujoco_assets import (
    extract_rendering_assets,
)

from .mujoco_metadata import (
    extract_rendering_metadata,
)


@dataclass(frozen=True, slots=True)
class RenderingScene:

    revision: str

    metadata: RenderingMetadata

    manifest: AssetManifest

    _cache: AssetCache

    def get_asset(
        self,
        content_hash: str,
    ) -> VisualAsset:

        if not any(

            reference.content_hash == content_hash

            for reference in self.manifest.references
        ):

            raise AssetNotFoundError(
                f"Asset '{content_hash}' "
                "does not belong to this scene"
            )

        return self._cache.get(
            content_hash
        )

    def get_cache_statistics(
        self,
    ) -> AssetCacheStatistics:

        return self._cache.get_statistics()


def create_rendering_scene(
    model,
    model_name: str,
    cache: AssetCache | None = None,
) -> RenderingScene:

    if cache is None:
        cache = AssetCache()

    metadata = extract_rendering_metadata(

        model,

        model_name,
    )

    manifest = extract_rendering_assets(

        model,

        model_name,

        cache,

        metadata,
    )

    return RenderingScene(

        revision=uuid4().hex,

        metadata=metadata,

        manifest=manifest,

        _cache=cache,
    )
