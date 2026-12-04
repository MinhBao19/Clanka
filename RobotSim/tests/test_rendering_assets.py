from pathlib import Path

import mujoco
import numpy as np
import pytest

from robotsim.rendering import (
    AssetCache,
    AssetError,
    BinaryArray,
    extract_mesh_asset,
    extract_rendering_assets,
    extract_rendering_metadata,
    extract_texture_asset,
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


@pytest.fixture(scope="module")
def mesh_assets(model):

    return tuple(
        extract_mesh_asset(model, i)
        for i in range(model.nmesh)
    )


@pytest.fixture(scope="module")
def texture_assets(model):

    return tuple(
        extract_texture_asset(model, i)
        for i in range(model.ntex)
    )


def test_binary_array_roundtrip():

    original = np.arange(
        12,
        dtype=np.float32,
    ).reshape(4, 3)

    binary = BinaryArray.from_array(
        original
    )

    np.testing.assert_array_equal(
        binary.to_numpy(),
        original,
    )


def test_binary_array_readonly():

    binary = BinaryArray.from_array(
        np.zeros((4, 3))
    )

    assert not binary.to_numpy().flags.writeable

    with pytest.raises(ValueError):

        binary.to_numpy()[0, 0] = 1.0


def test_binary_array_independent():

    original = np.zeros((4, 3))

    binary = BinaryArray.from_array(
        original
    )

    original[:] = 10.0

    assert np.all(
        binary.to_numpy() == 0.0
    )


def test_binary_array_empty():

    binary = BinaryArray.from_array(
        np.empty((0, 3))
    )

    assert binary.shape == (0, 3)
    assert binary.byte_count == 0
    assert binary.element_count == 0


def test_binary_array_noncontiguous():

    original = np.arange(30).reshape(
        10,
        3,
    )[::2]

    binary = BinaryArray.from_array(
        original
    )

    np.testing.assert_array_equal(
        binary.to_numpy(),
        original,
    )


def test_mesh_count(model, mesh_assets):

    assert len(mesh_assets) == model.nmesh


def test_vertex_counts(model, mesh_assets):

    for i, asset in enumerate(mesh_assets):

        assert (
            asset.vertex_count
            == model.mesh_vertnum[i]
        )


def test_face_counts(model, mesh_assets):

    for i, asset in enumerate(mesh_assets):

        assert (
            asset.face_count
            == model.mesh_facenum[i]
        )


def test_vertex_dtype(mesh_assets):

    for asset in mesh_assets:

        assert (
            asset.vertices.to_numpy().dtype
            == np.dtype("<f4")
        )


def test_face_dtype(mesh_assets):

    for asset in mesh_assets:

        assert (
            asset.faces.to_numpy().dtype
            == np.dtype("<i4")
        )


def test_vertex_values(model, mesh_assets):

    for i, asset in enumerate(mesh_assets):

        address = model.mesh_vertadr[i]
        count = model.mesh_vertnum[i]

        expected = model.mesh_vert[
            address:address + count
        ]

        np.testing.assert_array_equal(
            asset.vertices.to_numpy(),
            expected,
        )


def test_face_values(model, mesh_assets):

    for i, asset in enumerate(mesh_assets):

        address = model.mesh_faceadr[i]
        count = model.mesh_facenum[i]

        expected = model.mesh_face[
            address:address + count
        ]

        np.testing.assert_array_equal(
            asset.faces.to_numpy(),
            expected,
        )


def test_face_index_bounds(mesh_assets):

    for asset in mesh_assets:

        faces = asset.faces.to_numpy()

        assert np.all(faces >= 0)

        assert np.all(
            faces < asset.vertex_count
        )


def test_normal_counts(model, mesh_assets):

    for i, asset in enumerate(mesh_assets):

        assert (
            asset.normal_count
            == model.mesh_normalnum[i]
        )


def test_normal_index_bounds(mesh_assets):

    for asset in mesh_assets:

        indices = asset.normal_indices.to_numpy()

        if indices.size:

            assert np.all(indices >= -1)

            assert np.all(
                indices < asset.normal_count
            )


def test_texcoord_counts(model, mesh_assets):

    for i, asset in enumerate(mesh_assets):

        assert (
            asset.texcoord_count
            == model.mesh_texcoordnum[i]
        )


def test_texcoord_index_bounds(mesh_assets):

    for asset in mesh_assets:

        indices = (
            asset.texcoord_indices.to_numpy()
        )

        if indices.size:

            assert np.all(indices >= -1)

            assert np.all(
                indices < asset.texcoord_count
            )


def test_finite_mesh_vertices(mesh_assets):

    for asset in mesh_assets:

        assert np.all(
            np.isfinite(
                asset.vertices.to_numpy()
            )
        )


def test_mesh_byte_count(mesh_assets):

    for asset in mesh_assets:

        expected = sum(
            len(array.data)
            for array in asset.arrays
        )

        assert asset.byte_count == expected


def test_mesh_hash_format(mesh_assets):

    for asset in mesh_assets:

        assert len(asset.content_hash) == 64

        int(asset.content_hash, 16)


def test_mesh_hash_deterministic(
    model,
    mesh_assets,
):

    asset = extract_mesh_asset(
        model,
        0,
    )

    assert (
        asset.content_hash
        == mesh_assets[0].content_hash
    )


def test_invalid_mesh_id(model):

    with pytest.raises(AssetError):

        extract_mesh_asset(
            model,
            model.nmesh,
        )


def test_negative_mesh_id(model):

    with pytest.raises(AssetError):

        extract_mesh_asset(model, -1)


def test_texture_count(
    model,
    texture_assets,
):

    assert (
        len(texture_assets)
        == model.ntex
    )


def test_texture_shapes(texture_assets):

    for asset in texture_assets:

        assert asset.pixels.shape == (
            asset.height,
            asset.width,
            asset.channels,
        )


def test_texture_dtype(texture_assets):

    for asset in texture_assets:

        assert (
            asset.pixels.to_numpy().dtype
            == np.uint8
        )


def test_texture_byte_count(
    model,
    texture_assets,
):

    assert sum(
        asset.byte_count
        for asset in texture_assets
    ) == model.tex_data.size


def test_texture_values(
    model,
    texture_assets,
):

    for i, asset in enumerate(texture_assets):

        address = int(model.tex_adr[i])

        expected = model.tex_data[
            address:
            address + asset.byte_count
        ]

        np.testing.assert_array_equal(

            asset.pixels.to_numpy().ravel(),

            expected,
        )


def test_texture_hash_deterministic(
    model,
    texture_assets,
):

    asset = extract_texture_asset(
        model,
        0,
    )

    assert (
        asset.content_hash
        == texture_assets[0].content_hash
    )


def test_invalid_texture_id(model):

    with pytest.raises(AssetError):

        extract_texture_asset(
            model,
            model.ntex,
        )


def test_manifest_counts(
    model,
    metadata,
):

    cache = AssetCache()

    manifest = extract_rendering_assets(
        model,
        "test_model",
        cache,
        metadata,
    )

    assert len(manifest.meshes) == model.nmesh

    assert (
        len(manifest.textures)
        == model.ntex
    )


def test_manifest_references(
    model,
    metadata,
):

    cache = AssetCache()

    manifest = extract_rendering_assets(
        model,
        "test_model",
        cache,
        metadata,
    )

    for reference in manifest.references:

        asset = cache.get(
            reference.content_hash
        )

        assert (
            asset.byte_count
            == reference.byte_count
        )


def test_manifest_mesh_lookup(model):

    cache = AssetCache()

    manifest = extract_rendering_assets(
        model,
        "test_model",
        cache,
    )

    for reference in manifest.meshes:

        assert manifest.get_mesh_reference(
            reference.source_id
        ) == reference


def test_manifest_texture_lookup(model):

    cache = AssetCache()

    manifest = extract_rendering_assets(
        model,
        "test_model",
        cache,
    )

    for reference in manifest.textures:

        assert manifest.get_texture_reference(
            reference.source_id
        ) == reference


def test_manifest_cache_reuse(model):

    cache = AssetCache()

    first = extract_rendering_assets(
        model,
        "first",
        cache,
    )

    initial_count = len(cache)

    second = extract_rendering_assets(
        model,
        "second",
        cache,
    )

    assert len(cache) == initial_count

    assert tuple(
        ref.content_hash
        for ref in first.references
    ) == tuple(
        ref.content_hash
        for ref in second.references
    )

    assert (
        cache.get_statistics().hits
        >= second.reference_count
    )


def test_manifest_unique_memory(model):

    cache = AssetCache()

    manifest = extract_rendering_assets(
        model,
        "test_model",
        cache,
    )

    assert (
        manifest.unique_byte_count
        == cache.get_statistics().byte_count
    )

    assert (
        manifest.unique_byte_count
        <= manifest.total_byte_count
    )
