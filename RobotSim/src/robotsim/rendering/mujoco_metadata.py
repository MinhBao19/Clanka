import mujoco

from .exceptions import RenderingMetadataError

from .metadata import (
    GeometryInfo,
    GeometryType,
    MaterialInfo,
    MeshInfo,
    RenderingMetadata,
    TextureInfo,
)


GEOMETRY_TYPES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE):
        GeometryType.PLANE,

    int(mujoco.mjtGeom.mjGEOM_HFIELD):
        GeometryType.HEIGHTFIELD,

    int(mujoco.mjtGeom.mjGEOM_SPHERE):
        GeometryType.SPHERE,

    int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        GeometryType.CAPSULE,

    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        GeometryType.ELLIPSOID,

    int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        GeometryType.CYLINDER,

    int(mujoco.mjtGeom.mjGEOM_BOX):
        GeometryType.BOX,

    int(mujoco.mjtGeom.mjGEOM_MESH):
        GeometryType.MESH,

    int(mujoco.mjtGeom.mjGEOM_SDF):
        GeometryType.SDF,
}


def float_tuple(values):

    return tuple(
        float(value)
        for value in values
    )


def quaternion_xyzw(values):

    w, x, y, z = values

    return (
        float(x),
        float(y),
        float(z),
        float(w),
    )


def optional_id(value):

    value = int(value)

    return value if value >= 0 else None


def object_name(
    model,
    object_type,
    index,
    prefix,
):

    name = mujoco.mj_id2name(
        model,
        object_type,
        index,
    )

    return (
        name
        if name
        else f"{prefix}_{index}"
    )


def extract_geometries(
    model,
) -> tuple[GeometryInfo, ...]:

    geometries = []

    for index in range(model.ngeom):

        geometry_type = GEOMETRY_TYPES.get(
            int(model.geom_type[index]),
            GeometryType.UNKNOWN,
        )

        body_id = int(
            model.geom_bodyid[index]
        )

        data_id = optional_id(
            model.geom_dataid[index]
        )

        material_id = optional_id(
            model.geom_matid[index]
        )

        geometry = GeometryInfo(

            id=index,

            name=object_name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                index,
                "geometry",
            ),

            type=geometry_type,

            body_id=body_id,

            body_name=object_name(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                body_id,
                "body",
            ),

            group=int(
                model.geom_group[index]
            ),

            position=float_tuple(
                model.geom_pos[index]
            ),

            orientation=quaternion_xyzw(
                model.geom_quat[index]
            ),

            size=float_tuple(
                model.geom_size[index]
            ),

            rgba=float_tuple(
                model.geom_rgba[index]
            ),

            material_id=material_id,

            mesh_id=(
                data_id
                if geometry_type == GeometryType.MESH
                else None
            ),

            heightfield_id=(
                data_id
                if geometry_type == GeometryType.HEIGHTFIELD
                else None
            ),

            collision_type=int(
                model.geom_contype[index]
            ),

            collision_affinity=int(
                model.geom_conaffinity[index]
            ),

            cast_shadow=bool(
                model.geom_castshadow[index]
            ),
        )

        geometries.append(geometry)

    return tuple(geometries)


def extract_meshes(
    model,
) -> tuple[MeshInfo, ...]:

    meshes = []

    for index in range(model.nmesh):

        meshes.append(

            MeshInfo(

                id=index,

                name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_MESH,
                    index,
                    "mesh",
                ),

                vertex_count=int(
                    model.mesh_vertnum[index]
                ),

                face_count=int(
                    model.mesh_facenum[index]
                ),

                normal_count=int(
                    model.mesh_normalnum[index]
                ),

                texcoord_count=int(
                    model.mesh_texcoordnum[index]
                ),

                position=float_tuple(
                    model.mesh_pos[index]
                ),

                orientation=quaternion_xyzw(
                    model.mesh_quat[index]
                ),

                scale=float_tuple(
                    model.mesh_scale[index]
                ),
            )
        )

    return tuple(meshes)


def extract_materials(
    model,
) -> tuple[MaterialInfo, ...]:

    materials = []

    for index in range(model.nmat):

        materials.append(

            MaterialInfo(

                id=index,

                name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_MATERIAL,
                    index,
                    "material",
                ),

                rgba=float_tuple(
                    model.mat_rgba[index]
                ),

                emission=float(
                    model.mat_emission[index]
                ),

                specular=float(
                    model.mat_specular[index]
                ),

                shininess=float(
                    model.mat_shininess[index]
                ),

                reflectance=float(
                    model.mat_reflectance[index]
                ),

                metallic=float(
                    model.mat_metallic[index]
                ),

                roughness=float(
                    model.mat_roughness[index]
                ),

                texture_ids=tuple(
                    optional_id(value)
                    for value in model.mat_texid[index]
                ),

                texture_repeat=float_tuple(
                    model.mat_texrepeat[index]
                ),

                texture_uniform=bool(
                    model.mat_texuniform[index]
                ),
            )
        )

    return tuple(materials)


def extract_textures(
    model,
) -> tuple[TextureInfo, ...]:

    textures = []

    for index in range(model.ntex):

        textures.append(

            TextureInfo(

                id=index,

                name=object_name(
                    model,
                    mujoco.mjtObj.mjOBJ_TEXTURE,
                    index,
                    "texture",
                ),

                type=int(
                    model.tex_type[index]
                ),

                colourspace=int(
                    model.tex_colorspace[index]
                ),

                width=int(
                    model.tex_width[index]
                ),

                height=int(
                    model.tex_height[index]
                ),

                channels=int(
                    model.tex_nchannel[index]
                ),
            )
        )

    return tuple(textures)


def extract_rendering_metadata(
    model,
    model_name: str,
) -> RenderingMetadata:

    try:

        return RenderingMetadata(

            model_name=model_name,

            geometries=extract_geometries(
                model
            ),

            meshes=extract_meshes(
                model
            ),

            materials=extract_materials(
                model
            ),

            textures=extract_textures(
                model
            ),
        )

    except Exception as exc:

        raise RenderingMetadataError(
            f"Failed to extract rendering metadata "
            f"for '{model_name}': {exc}"
        ) from exc
