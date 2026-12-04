from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from robotsim.rendering import (
    AssetCache,
    AssetError,
    AssetNotFoundError,
    AssetType,
    BinaryArray,
    MeshAsset,
    TextureAsset,
)


@pytest.fixture
def mesh():

    return MeshAsset(

        vertices=BinaryArray.from_array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
            ],
            dtype="<f4",
        ),

        faces=BinaryArray.from_array(
            [[0, 1, 2]],
            dtype="<i4",
        ),

        normals=BinaryArray.from_array(
            [[0, 0, 1]],
            dtype="<f4",
        ),

        normal_indices=BinaryArray.from_array(
            [[0, 0, 0]],
            dtype="<i4",
        ),

        texcoords=BinaryArray.from_array(
            np.empty((0, 2)),
            dtype="<f4",
        ),

        texcoord_indices=BinaryArray.from_array(
            np.empty((0, 3)),
            dtype="<i4",
        ),
    )


@pytest.fixture
def texture():

    return TextureAsset(

        texture_type=0,

        colourspace=0,

        width=4,

        height=4,

        channels=3,

        pixels=BinaryArray.from_array(
            np.zeros(
                (4, 4, 3),
                dtype=np.uint8,
            )
        ),
    )


def test_empty_cache():

    cache = AssetCache()

    assert len(cache) == 0


def test_register_mesh(mesh):

    cache = AssetCache()

    key = cache.register(mesh)

    assert key == mesh.content_hash

    assert len(cache) == 1


def test_register_texture(texture):

    cache = AssetCache()

    key = cache.register(texture)

    assert key == texture.content_hash

    assert len(cache) == 1


def test_lookup(mesh):

    cache = AssetCache()

    key = cache.register(mesh)

    assert cache.get(key) is mesh


def test_contains(mesh):

    cache = AssetCache()

    key = cache.register(mesh)

    assert key in cache


def test_mesh_lookup(mesh):

    cache = AssetCache()

    key = cache.register(mesh)

    assert cache.get_mesh(key) is mesh


def test_texture_lookup(texture):

    cache = AssetCache()

    key = cache.register(texture)

    assert cache.get_texture(key) is texture


def test_unknown_asset():

    cache = AssetCache()

    with pytest.raises(AssetNotFoundError):

        cache.get("unknown")


def test_wrong_mesh_type(texture):

    cache = AssetCache()

    key = cache.register(texture)

    with pytest.raises(AssetError):

        cache.get_mesh(key)


def test_wrong_texture_type(mesh):

    cache = AssetCache()

    key = cache.register(mesh)

    with pytest.raises(AssetError):

        cache.get_texture(key)


def test_invalid_asset():

    cache = AssetCache()

    with pytest.raises(AssetError):

        cache.register("invalid")


def test_duplicate_asset(mesh):

    cache = AssetCache()

    first = cache.register(mesh)
    second = cache.register(mesh)

    assert first == second
    assert len(cache) == 1


def test_equivalent_asset(mesh):

    cache = AssetCache()

    equivalent = replace(mesh)

    assert equivalent is not mesh

    assert (
        cache.register(mesh)
        == cache.register(equivalent)
    )

    assert len(cache) == 1


def test_modified_asset(mesh):

    cache = AssetCache()

    modified = replace(

        mesh,

        vertices=BinaryArray.from_array(

            mesh.vertices.to_numpy() * 2,

            dtype="<f4",
        ),
    )

    assert (
        cache.register(mesh)
        != cache.register(modified)
    )

    assert len(cache) == 2


def test_texture_colourspace_hash(texture):

    modified = replace(

        texture,

        colourspace=texture.colourspace + 1,
    )

    assert (
        modified.content_hash
        != texture.content_hash
    )


def test_list_assets(mesh, texture):

    cache = AssetCache()

    cache.register(mesh)
    cache.register(texture)

    assert len(cache.list()) == 2


def test_list_meshes(mesh, texture):

    cache = AssetCache()

    cache.register(mesh)
    cache.register(texture)

    assert cache.list(
        AssetType.MESH
    ) == (mesh,)


def test_list_textures(mesh, texture):

    cache = AssetCache()

    cache.register(mesh)
    cache.register(texture)

    assert cache.list(
        AssetType.TEXTURE
    ) == (texture,)


def test_statistics(mesh, texture):

    cache = AssetCache()

    cache.register(mesh)
    cache.register(texture)
    cache.register(mesh)

    stats = cache.get_statistics()

    assert stats.asset_count == 2

    assert stats.mesh_count == 1

    assert stats.texture_count == 1

    assert stats.hits == 1

    assert stats.misses == 2

    assert stats.byte_count == (
        mesh.byte_count
        + texture.byte_count
    )

    assert stats.hit_rate == pytest.approx(
        1 / 3
    )


def test_empty_statistics():

    stats = AssetCache().get_statistics()

    assert stats.hit_rate == 0.0

    assert stats.byte_count == 0


def test_clear(mesh):

    cache = AssetCache()

    cache.register(mesh)

    cache.clear()

    assert len(cache) == 0

    stats = cache.get_statistics()

    assert stats.hits == 0

    assert stats.misses == 0


def test_concurrent_registration(mesh):

    cache = AssetCache()

    with ThreadPoolExecutor(
        max_workers=8,
    ) as executor:

        hashes = tuple(
            executor.map(
                cache.register,
                [mesh] * 100,
            )
        )

    assert len(set(hashes)) == 1

    assert len(cache) == 1

    stats = cache.get_statistics()

    assert stats.hits == 99

    assert stats.misses == 1


def test_concurrent_lookup(mesh):

    cache = AssetCache()

    key = cache.register(mesh)

    with ThreadPoolExecutor(
        max_workers=8,
    ) as executor:

        assets = tuple(
            executor.map(
                cache.get,
                [key] * 100,
            )
        )

    assert all(
        asset is mesh
        for asset in assets
    )
