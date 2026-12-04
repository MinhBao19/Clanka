from dataclasses import dataclass
from enum import Enum
from hashlib import sha256

import numpy as np


class AssetType(str, Enum):
    MESH = "mesh"
    TEXTURE = "texture"


@dataclass(frozen=True, slots=True)
class BinaryArray:

    dtype: str
    shape: tuple[int, ...]
    data: bytes

    @classmethod
    def from_array(
        cls,
        array,
        dtype=None,
    ) -> "BinaryArray":

        array = np.ascontiguousarray(
            array,
            dtype=dtype,
        )

        return cls(
            dtype=array.dtype.str,
            shape=tuple(array.shape),
            data=array.tobytes(),
        )

    @property
    def byte_count(self) -> int:
        return len(self.data)

    @property
    def element_count(self) -> int:
        return int(np.prod(self.shape))

    def to_numpy(self) -> np.ndarray:

        return np.frombuffer(
            self.data,
            dtype=np.dtype(self.dtype),
        ).reshape(self.shape)

    def update_hash(self, hasher):

        header = (
            f"{self.dtype}:"
            f"{self.shape}:"
            f"{self.byte_count}:"
        ).encode("utf-8")

        hasher.update(header)
        hasher.update(self.data)


@dataclass(frozen=True, slots=True)
class MeshAsset:

    vertices: BinaryArray
    faces: BinaryArray

    normals: BinaryArray
    normal_indices: BinaryArray

    texcoords: BinaryArray
    texcoord_indices: BinaryArray

    @property
    def type(self) -> AssetType:
        return AssetType.MESH

    @property
    def vertex_count(self) -> int:
        return self.vertices.shape[0]

    @property
    def face_count(self) -> int:
        return self.faces.shape[0]

    @property
    def normal_count(self) -> int:
        return self.normals.shape[0]

    @property
    def texcoord_count(self) -> int:
        return self.texcoords.shape[0]

    @property
    def has_normals(self) -> bool:
        return self.normal_count > 0

    @property
    def has_texcoords(self) -> bool:
        return self.texcoord_count > 0

    @property
    def byte_count(self) -> int:

        return sum(
            array.byte_count
            for array in self.arrays
        )

    @property
    def arrays(self) -> tuple[BinaryArray, ...]:

        return (
            self.vertices,
            self.faces,
            self.normals,
            self.normal_indices,
            self.texcoords,
            self.texcoord_indices,
        )

    @property
    def content_hash(self) -> str:

        hasher = sha256()

        hasher.update(b"robotsim:mesh:v1:")

        for array in self.arrays:
            array.update_hash(hasher)

        return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class TextureAsset:

    texture_type: int
    colourspace: int

    width: int
    height: int
    channels: int

    pixels: BinaryArray

    @property
    def type(self) -> AssetType:
        return AssetType.TEXTURE

    @property
    def byte_count(self) -> int:
        return self.pixels.byte_count

    @property
    def content_hash(self) -> str:

        hasher = sha256()

        hasher.update(
            (
                f"robotsim:texture:v1:"
                f"{self.texture_type}:"
                f"{self.colourspace}:"
                f"{self.width}:"
                f"{self.height}:"
                f"{self.channels}:"
            ).encode("utf-8")
        )

        self.pixels.update_hash(hasher)

        return hasher.hexdigest()


VisualAsset = MeshAsset | TextureAsset


@dataclass(frozen=True, slots=True)
class AssetReference:

    source_id: int
    source_name: str

    asset_type: AssetType
    content_hash: str

    byte_count: int


@dataclass(frozen=True, slots=True)
class AssetManifest:

    model_name: str

    meshes: tuple[AssetReference, ...]
    textures: tuple[AssetReference, ...]

    @property
    def references(self) -> tuple[AssetReference, ...]:

        return self.meshes + self.textures

    @property
    def reference_count(self) -> int:

        return len(self.references)

    @property
    def unique_asset_count(self) -> int:

        return len({
            reference.content_hash
            for reference in self.references
        })

    @property
    def total_byte_count(self) -> int:

        return sum(
            reference.byte_count
            for reference in self.references
        )

    @property
    def unique_byte_count(self) -> int:

        unique = {
            reference.content_hash:
                reference.byte_count
            for reference in self.references
        }

        return sum(unique.values())

    def get_mesh_reference(
        self,
        mesh_id: int,
    ) -> AssetReference:

        for reference in self.meshes:

            if reference.source_id == mesh_id:
                return reference

        raise KeyError(
            f"Unknown mesh ID: {mesh_id}"
        )

    def get_texture_reference(
        self,
        texture_id: int,
    ) -> AssetReference:

        for reference in self.textures:

            if reference.source_id == texture_id:
                return reference

        raise KeyError(
            f"Unknown texture ID: {texture_id}"
        )
