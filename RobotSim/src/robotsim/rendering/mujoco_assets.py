import numpy as np

from .assets import (
    AssetManifest,
    AssetReference,
    AssetType,
    BinaryArray,
    MeshAsset,
    TextureAsset,
)

from .cache import AssetCache

from .exceptions import AssetError

from .metadata import RenderingMetadata

from .mujoco_metadata import (
    extract_rendering_metadata,
)


FLOAT_DTYPE = np.dtype("<f4")
INDEX_DTYPE = np.dtype("<i4")
PIXEL_DTYPE = np.dtype("uint8")


def _extract_array(
    source,
    address: int,
    count: int,
    width: int,
    dtype,
) -> BinaryArray:

    address = int(address)
    count = int(count)

    if count < 0:

        raise AssetError(
            f"Invalid array count: {count}"
        )

    if count == 0:

        return BinaryArray.from_array(
            np.empty(
                (0, width),
                dtype=dtype,
            )
        )

    if address < 0:

        raise AssetError(
            f"Invalid array address: {address}"
        )

    end = address + count

    if end > len(source):

        raise AssetError(
            f"Array slice [{address}:{end}] "
            f"exceeds source length {len(source)}"
        )

    array = np.asarray(
        source[address:end],
        dtype=dtype,
    ).reshape(count, width)

    return BinaryArray.from_array(array)


def _validate_indices(
    indices: BinaryArray,
    count: int,
    name: str,
    allow_missing: bool = False,
):

    array = indices.to_numpy()

    if array.size == 0:
        return

    minimum = -1 if allow_missing else 0

    if np.any(array < minimum):

        raise AssetError(
            f"Invalid negative index in {name}"
        )

    if np.any(array >= count):

        raise AssetError(
            f"Index out of range in {name}: "
            f"maximum allowed index is {count - 1}"
        )


def extract_mesh_asset(
    model,
    mesh_id: int,
) -> MeshAsset:

    if not 0 <= mesh_id < model.nmesh:

        raise AssetError(
            f"Unknown mesh ID: {mesh_id}"
        )

    vertex_address = int(
        model.mesh_vertadr[mesh_id]
    )

    vertex_count = int(
        model.mesh_vertnum[mesh_id]
    )

    face_address = int(
        model.mesh_faceadr[mesh_id]
    )

    face_count = int(
        model.mesh_facenum[mesh_id]
    )

    normal_address = int(
        model.mesh_normaladr[mesh_id]
    )

    normal_count = int(
        model.mesh_normalnum[mesh_id]
    )

    texcoord_address = int(
        model.mesh_texcoordadr[mesh_id]
    )

    texcoord_count = int(
        model.mesh_texcoordnum[mesh_id]
    )

    vertices = _extract_array(
        model.mesh_vert,
        vertex_address,
        vertex_count,
        3,
        FLOAT_DTYPE,
    )

    faces = _extract_array(
        model.mesh_face,
        face_address,
        face_count,
        3,
        INDEX_DTYPE,
    )

    normals = _extract_array(
        model.mesh_normal,
        normal_address,
        normal_count,
        3,
        FLOAT_DTYPE,
    )

    normal_indices = _extract_array(
        model.mesh_facenormal,
        face_address,
        face_count if normal_count else 0,
        3,
        INDEX_DTYPE,
    )

    texcoords = _extract_array(
        model.mesh_texcoord,
        texcoord_address,
        texcoord_count,
        2,
        FLOAT_DTYPE,
    )

    texcoord_indices = _extract_array(
        model.mesh_facetexcoord,
        face_address,
        face_count if texcoord_count else 0,
        3,
        INDEX_DTYPE,
    )

    _validate_indices(
        faces,
        vertex_count,
        "mesh faces",
    )

    _validate_indices(
        normal_indices,
        normal_count,
        "mesh normal indices",
        allow_missing=True,
    )

    _validate_indices(
        texcoord_indices,
        texcoord_count,
        "mesh texture-coordinate indices",
        allow_missing=True,
    )

    for name, array in (
        ("vertices", vertices),
        ("normals", normals),
        ("texture coordinates", texcoords),
    ):

        if not np.all(
            np.isfinite(array.to_numpy())
        ):

            raise AssetError(
                f"Non-finite values in mesh {name}"
            )

    return MeshAsset(

        vertices=vertices,

        faces=faces,

        normals=normals,

        normal_indices=normal_indices,

        texcoords=texcoords,

        texcoord_indices=texcoord_indices,
    )


def extract_texture_asset(
    model,
    texture_id: int,
) -> TextureAsset:

    if not 0 <= texture_id < model.ntex:

        raise AssetError(
            f"Unknown texture ID: {texture_id}"
        )

    width = int(
        model.tex_width[texture_id]
    )

    height = int(
        model.tex_height[texture_id]
    )

    channels = int(
        model.tex_nchannel[texture_id]
    )

    address = int(
        model.tex_adr[texture_id]
    )

    if min(width, height, channels) <= 0:

        raise AssetError(
            f"Invalid texture dimensions "
            f"for texture {texture_id}"
        )

    byte_count = (
        width
        * height
        * channels
    )

    end = address + byte_count

    if (
        address < 0
        or end > model.tex_data.size
    ):

        raise AssetError(
            f"Invalid texture data range "
            f"for texture {texture_id}"
        )

    pixels = np.asarray(

        model.tex_data[address:end],

        dtype=PIXEL_DTYPE,

    ).reshape(
        height,
        width,
        channels,
    )

    return TextureAsset(

        texture_type=int(
            model.tex_type[texture_id]
        ),

        colourspace=int(
            model.tex_colorspace[texture_id]
        ),

        width=width,

        height=height,

        channels=channels,

        pixels=BinaryArray.from_array(
            pixels
        ),
    )


def extract_rendering_assets(
    model,
    model_name: str,
    cache: AssetCache,
    metadata: RenderingMetadata | None = None,
) -> AssetManifest:

    if metadata is None:

        metadata = extract_rendering_metadata(
            model,
            model_name,
        )

    if (
        metadata.mesh_count != model.nmesh
        or metadata.texture_count != model.ntex
    ):

        raise AssetError(
            "Rendering metadata does not match "
            "the supplied model dimensions"
        )

    meshes = []
    textures = []

    for mesh in metadata.meshes:

        asset = extract_mesh_asset(
            model,
            mesh.id,
        )

        content_hash = cache.register(
            asset
        )

        meshes.append(

            AssetReference(

                source_id=mesh.id,

                source_name=mesh.name,

                asset_type=AssetType.MESH,

                content_hash=content_hash,

                byte_count=asset.byte_count,
            )
        )

    for texture in metadata.textures:

        asset = extract_texture_asset(
            model,
            texture.id,
        )

        content_hash = cache.register(
            asset
        )

        textures.append(

            AssetReference(

                source_id=texture.id,

                source_name=texture.name,

                asset_type=AssetType.TEXTURE,

                content_hash=content_hash,

                byte_count=asset.byte_count,
            )
        )

    return AssetManifest(

        model_name=model_name,

        meshes=tuple(meshes),

        textures=tuple(textures),
    )
