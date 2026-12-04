from dataclasses import dataclass
from threading import RLock

from .assets import (
    AssetType,
    MeshAsset,
    TextureAsset,
    VisualAsset,
)

from .exceptions import (
    AssetError,
    AssetNotFoundError,
)


@dataclass(frozen=True, slots=True)
class AssetCacheStatistics:

    asset_count: int

    mesh_count: int
    texture_count: int

    byte_count: int

    hits: int
    misses: int

    @property
    def request_count(self) -> int:

        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:

        if self.request_count == 0:
            return 0.0

        return (
            self.hits
            / self.request_count
        )


class AssetCache:

    def __init__(self):

        self._lock = RLock()

        self._assets: dict[
            str,
            VisualAsset,
        ] = {}

        self._hits = 0
        self._misses = 0

    def __len__(self) -> int:

        with self._lock:
            return len(self._assets)

    def __contains__(
        self,
        content_hash: str,
    ) -> bool:

        with self._lock:

            return (
                content_hash in self._assets
            )

    def register(
        self,
        asset: VisualAsset,
    ) -> str:

        if not isinstance(
            asset,
            (MeshAsset, TextureAsset),
        ):

            raise AssetError(
                "Unsupported asset type"
            )

        content_hash = asset.content_hash

        with self._lock:

            if content_hash in self._assets:

                self._hits += 1

            else:

                self._assets[content_hash] = asset

                self._misses += 1

        return content_hash

    def get(
        self,
        content_hash: str,
    ) -> VisualAsset:

        with self._lock:

            try:

                return self._assets[
                    content_hash
                ]

            except KeyError as exc:

                raise AssetNotFoundError(
                    f"Unknown asset: {content_hash}"
                ) from exc

    def get_mesh(
        self,
        content_hash: str,
    ) -> MeshAsset:

        asset = self.get(content_hash)

        if not isinstance(asset, MeshAsset):

            raise AssetError(
                f"Asset '{content_hash}' "
                "is not a mesh"
            )

        return asset

    def get_texture(
        self,
        content_hash: str,
    ) -> TextureAsset:

        asset = self.get(content_hash)

        if not isinstance(asset, TextureAsset):

            raise AssetError(
                f"Asset '{content_hash}' "
                "is not a texture"
            )

        return asset

    def hashes(self) -> tuple[str, ...]:

        with self._lock:

            return tuple(
                self._assets.keys()
            )

    def list(
        self,
        asset_type: AssetType | None = None,
    ) -> tuple[VisualAsset, ...]:

        with self._lock:

            if asset_type is None:

                return tuple(
                    self._assets.values()
                )

            return tuple(
                asset
                for asset in self._assets.values()
                if asset.type == asset_type
            )

    def get_statistics(
        self,
    ) -> AssetCacheStatistics:

        with self._lock:

            assets = tuple(
                self._assets.values()
            )

            return AssetCacheStatistics(

                asset_count=len(assets),

                mesh_count=sum(
                    asset.type == AssetType.MESH
                    for asset in assets
                ),

                texture_count=sum(
                    asset.type == AssetType.TEXTURE
                    for asset in assets
                ),

                byte_count=sum(
                    asset.byte_count
                    for asset in assets
                ),

                hits=self._hits,

                misses=self._misses,
            )

    def clear(self):

        with self._lock:

            self._assets.clear()

            self._hits = 0
            self._misses = 0
