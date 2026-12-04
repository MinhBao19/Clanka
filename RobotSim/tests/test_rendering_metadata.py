from dataclasses import FrozenInstanceError
from pathlib import Path

import mujoco
import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from robotsim.rendering import (
    GeometryType,
    extract_rendering_metadata,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(
    scope="module",
    params=[
        "franka_emika_panda",
        "universal_robots_ur5e",
    ],
)
def model(request):

    return mujoco.MjModel.from_xml_path(
        str(
            ROOT
            / "assets"
            / "robots"
            / request.param
            / "scene.xml"
        )
    )


@pytest.fixture(scope="module")
def metadata(model):

    return extract_rendering_metadata(
        model,
        "test_model",
    )


def test_model_name(metadata):

    assert metadata.model_name == "test_model"


def test_geometry_count(model, metadata):

    assert metadata.geometry_count == model.ngeom


def test_mesh_count(model, metadata):

    assert metadata.mesh_count == model.nmesh


def test_material_count(model, metadata):

    assert metadata.material_count == model.nmat


def test_texture_count(model, metadata):

    assert metadata.texture_count == model.ntex


def test_geometry_ids(metadata):

    assert tuple(
        geometry.id
        for geometry in metadata.geometries
    ) == tuple(
        range(metadata.geometry_count)
    )


def test_geometry_names(metadata):

    assert all(
        geometry.name
        for geometry in metadata.geometries
    )


def test_geometry_types(metadata):

    assert all(
        geometry.type != GeometryType.UNKNOWN
        for geometry in metadata.geometries
    )


def test_geometry_body_ids(model, metadata):

    for geometry in metadata.geometries:

        assert (
            0 <= geometry.body_id < model.nbody
        )


def test_geometry_body_names(model, metadata):

    for geometry in metadata.geometries:

        expected = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            geometry.body_id,
        )

        if expected:

            assert geometry.body_name == expected


def test_geometry_positions(model, metadata):

    for geometry in metadata.geometries:

        np.testing.assert_allclose(
            geometry.position,
            model.geom_pos[geometry.id],
        )


def test_geometry_quaternions(metadata):

    for geometry in metadata.geometries:

        assert np.isclose(
            np.linalg.norm(
                geometry.orientation
            ),
            1.0,
        )


def test_geometry_quaternion_convention(
    model,
    metadata,
):

    for geometry in metadata.geometries:

        native = model.geom_quat[
            geometry.id
        ]

        expected = native[
            [1, 2, 3, 0]
        ]

        np.testing.assert_allclose(
            geometry.orientation,
            expected,
        )


def test_geometry_sizes(model, metadata):

    for geometry in metadata.geometries:

        np.testing.assert_allclose(
            geometry.size,
            model.geom_size[geometry.id],
        )


def test_geometry_colours(model, metadata):

    for geometry in metadata.geometries:

        np.testing.assert_allclose(
            geometry.rgba,
            model.geom_rgba[geometry.id],
        )


def test_geometry_groups(model, metadata):

    expected = tuple(
        sorted(
            set(
                int(value)
                for value in model.geom_group
            )
        )
    )

    assert metadata.geometry_groups == expected


def test_group_lookup(metadata):

    for group in metadata.geometry_groups:

        geometries = metadata.get_group_geometries(
            group
        )

        assert geometries

        assert all(
            geometry.group == group
            for geometry in geometries
        )


def test_body_lookup(model, metadata):

    for body_id in range(model.nbody):

        geometries = metadata.get_body_geometries(
            body_id
        )

        assert all(
            geometry.body_id == body_id
            for geometry in geometries
        )

        expected = np.count_nonzero(
            model.geom_bodyid == body_id
        )

        assert len(geometries) == expected


def test_mesh_references(metadata):

    for geometry in metadata.geometries:

        if geometry.is_mesh:

            assert geometry.mesh_id is not None

            mesh = metadata.get_mesh(
                geometry.mesh_id
            )

            assert mesh.vertex_count > 0
            assert mesh.face_count > 0


def test_material_references(metadata):

    for geometry in metadata.geometries:

        if geometry.material_id is not None:

            material = metadata.get_material(
                geometry.material_id
            )

            assert (
                material.id
                == geometry.material_id
            )


def test_texture_references(metadata):

    for material in metadata.materials:

        for texture_id in material.texture_ids:

            if texture_id is not None:

                texture = metadata.get_texture(
                    texture_id
                )

                assert texture.id == texture_id


def test_mesh_vertex_counts(model, metadata):

    for mesh in metadata.meshes:

        assert (
            mesh.vertex_count
            == model.mesh_vertnum[mesh.id]
        )


def test_mesh_face_counts(model, metadata):

    for mesh in metadata.meshes:

        assert (
            mesh.face_count
            == model.mesh_facenum[mesh.id]
        )


def test_mesh_normal_counts(model, metadata):

    for mesh in metadata.meshes:

        assert (
            mesh.normal_count
            == model.mesh_normalnum[mesh.id]
        )


def test_texture_dimensions(metadata):

    for texture in metadata.textures:

        assert texture.width > 0
        assert texture.height > 0
        assert texture.channels > 0
        assert texture.byte_count > 0


def test_texture_byte_counts(model, metadata):

    assert sum(
        texture.byte_count
        for texture in metadata.textures
    ) == model.tex_data.size


def test_geometry_lookup(metadata):

    for geometry in metadata.geometries:

        assert (
            metadata.get_geometry(geometry.id)
            is geometry
        )


def test_unknown_geometry(metadata):

    with pytest.raises(KeyError):

        metadata.get_geometry(
            metadata.geometry_count
        )


def test_negative_geometry_id(metadata):

    with pytest.raises(KeyError):

        metadata.get_geometry(-1)


def test_unknown_mesh(metadata):

    with pytest.raises(KeyError):

        metadata.get_mesh(
            metadata.mesh_count
        )


def test_unknown_material(metadata):

    with pytest.raises(KeyError):

        metadata.get_material(
            metadata.material_count
        )


def test_unknown_texture(metadata):

    with pytest.raises(KeyError):

        metadata.get_texture(
            metadata.texture_count
        )


def test_immutable_metadata(metadata):

    with pytest.raises(FrozenInstanceError):

        metadata.model_name = "modified"


def test_immutable_geometry(metadata):

    geometry = metadata.geometries[0]

    with pytest.raises(FrozenInstanceError):

        geometry.group = 99


def test_world_geometry_reconstruction(
    model,
    metadata,
):

    data = mujoco.MjData(model)

    if model.nkey:

        mujoco.mj_resetDataKeyframe(
            model,
            data,
            0,
        )

    else:

        mujoco.mj_resetData(
            model,
            data,
        )

    mujoco.mj_forward(
        model,
        data,
    )

    for geometry in metadata.geometries:

        body_position = data.xpos[
            geometry.body_id
        ]

        body_rotation = data.xmat[
            geometry.body_id
        ].reshape(3, 3)

        local_position = np.asarray(
            geometry.position
        )

        local_rotation = Rotation.from_quat(
            geometry.orientation
        ).as_matrix()

        world_position = (
            body_position
            + body_rotation @ local_position
        )

        world_rotation = (
            body_rotation @ local_rotation
        )

        np.testing.assert_allclose(

            world_position,

            data.geom_xpos[
                geometry.id
            ],

            atol=1e-8,

            err_msg=(
                f"Position mismatch: "
                f"{geometry.name}"
            ),
        )

        np.testing.assert_allclose(

            world_rotation,

            data.geom_xmat[
                geometry.id
            ].reshape(3, 3),

            atol=1e-8,

            err_msg=(
                f"Rotation mismatch: "
                f"{geometry.name}"
            ),
        )
