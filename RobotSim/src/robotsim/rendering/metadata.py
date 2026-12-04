from dataclasses import dataclass
from enum import Enum


Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Colour = tuple[float, float, float, float]


class GeometryType(str, Enum):

    PLANE = "plane"
    HEIGHTFIELD = "heightfield"
    SPHERE = "sphere"
    CAPSULE = "capsule"
    ELLIPSOID = "ellipsoid"
    CYLINDER = "cylinder"
    BOX = "box"
    MESH = "mesh"
    SDF = "sdf"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class GeometryInfo:

    id: int
    name: str

    type: GeometryType

    body_id: int
    body_name: str

    group: int

    position: Vector3
    orientation: Quaternion

    size: Vector3

    rgba: Colour

    material_id: int | None

    mesh_id: int | None

    heightfield_id: int | None

    collision_type: int
    collision_affinity: int

    cast_shadow: bool

    @property
    def is_mesh(self) -> bool:

        return self.type == GeometryType.MESH

    @property
    def is_collision_enabled(self) -> bool:

        return (
            self.collision_type != 0
            or self.collision_affinity != 0
        )

    @property
    def is_transparent(self) -> bool:

        return self.rgba[3] < 1.0


@dataclass(frozen=True, slots=True)
class MeshInfo:

    id: int
    name: str

    vertex_count: int
    face_count: int

    normal_count: int
    texcoord_count: int

    position: Vector3
    orientation: Quaternion
    scale: Vector3


@dataclass(frozen=True, slots=True)
class MaterialInfo:

    id: int
    name: str

    rgba: Colour

    emission: float
    specular: float
    shininess: float
    reflectance: float

    metallic: float
    roughness: float

    texture_ids: tuple[int | None, ...]

    texture_repeat: tuple[float, float]
    texture_uniform: bool


@dataclass(frozen=True, slots=True)
class TextureInfo:

    id: int
    name: str

    type: int
    colourspace: int

    width: int
    height: int
    channels: int

    @property
    def byte_count(self) -> int:

        return (
            self.width
            * self.height
            * self.channels
        )


@dataclass(frozen=True, slots=True)
class RenderingMetadata:

    model_name: str

    geometries: tuple[GeometryInfo, ...]
    meshes: tuple[MeshInfo, ...]
    materials: tuple[MaterialInfo, ...]
    textures: tuple[TextureInfo, ...]

    @property
    def geometry_count(self) -> int:

        return len(self.geometries)

    @property
    def mesh_count(self) -> int:

        return len(self.meshes)

    @property
    def material_count(self) -> int:

        return len(self.materials)

    @property
    def texture_count(self) -> int:

        return len(self.textures)

    @property
    def geometry_groups(self) -> tuple[int, ...]:

        return tuple(
            sorted({
                geometry.group
                for geometry in self.geometries
            })
        )

    def get_geometry(
        self,
        geometry_id: int,
    ) -> GeometryInfo:

        if not 0 <= geometry_id < len(self.geometries):
            raise KeyError(
                f"Unknown geometry ID: {geometry_id}"
            )

        return self.geometries[geometry_id]

    def get_mesh(
        self,
        mesh_id: int,
    ) -> MeshInfo:

        if not 0 <= mesh_id < len(self.meshes):
            raise KeyError(
                f"Unknown mesh ID: {mesh_id}"
            )

        return self.meshes[mesh_id]

    def get_material(
        self,
        material_id: int,
    ) -> MaterialInfo:

        if not 0 <= material_id < len(self.materials):
            raise KeyError(
                f"Unknown material ID: {material_id}"
            )

        return self.materials[material_id]

    def get_texture(
        self,
        texture_id: int,
    ) -> TextureInfo:

        if not 0 <= texture_id < len(self.textures):
            raise KeyError(
                f"Unknown texture ID: {texture_id}"
            )

        return self.textures[texture_id]

    def get_body_geometries(
        self,
        body_id: int,
    ) -> tuple[GeometryInfo, ...]:

        return tuple(
            geometry
            for geometry in self.geometries
            if geometry.body_id == body_id
        )

    def get_group_geometries(
        self,
        group: int,
    ) -> tuple[GeometryInfo, ...]:

        return tuple(
            geometry
            for geometry in self.geometries
            if geometry.group == group
        )
