from pathlib import Path

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine

from robotsim.rendering import (
    AssetNotFoundError,
    AssetType,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(
    params=[
        "simulation.yaml",
        "ur5e.yaml",
        "multi_robot.yaml",
    ],
)
def engine(request):

    config = ConfigLoader(ROOT).load(

        ROOT / "configs" / request.param
    )

    config.simulation.mode = "fixed_step"

    with SimulationEngine(config) as engine:

        yield engine


def test_rendering_metadata(engine):

    metadata = engine.get_rendering_metadata()

    info = engine.get_model_info()

    assert (
        metadata.geometry_count
        == info.geometry_count
    )


def test_metadata_cached(engine):

    first = engine.get_rendering_metadata()

    second = engine.get_rendering_metadata()

    assert first is second


def test_manifest_cached(engine):

    first = engine.get_asset_manifest()

    second = engine.get_asset_manifest()

    assert first is second


def test_manifest_dimensions(engine):

    metadata = engine.get_rendering_metadata()

    manifest = engine.get_asset_manifest()

    assert len(manifest.meshes) == (
        metadata.mesh_count
    )

    assert len(manifest.textures) == (
        metadata.texture_count
    )


def test_mesh_assets(engine):

    manifest = engine.get_asset_manifest()

    for reference in manifest.meshes:

        asset = engine.get_rendering_asset(

            reference.content_hash
        )

        assert asset.type == AssetType.MESH

        assert (
            asset.byte_count
            == reference.byte_count
        )


def test_texture_assets(engine):

    manifest = engine.get_asset_manifest()

    for reference in manifest.textures:

        asset = engine.get_rendering_asset(

            reference.content_hash
        )

        assert asset.type == AssetType.TEXTURE

        assert (
            asset.byte_count
            == reference.byte_count
        )


def test_unknown_asset(engine):

    with pytest.raises(AssetNotFoundError):

        engine.get_rendering_asset(
            "unknown"
        )


def test_cache_statistics(engine):

    manifest = engine.get_asset_manifest()

    stats = engine.get_asset_cache_statistics()

    assert (
        stats.asset_count
        == manifest.unique_asset_count
    )

    assert (
        stats.byte_count
        == manifest.unique_byte_count
    )


def test_scene_revision(engine):

    revision = engine.get_scene_revision()

    assert revision

    assert revision == (
        engine.get_scene_revision()
    )


def test_snapshot_revision(engine):

    snapshot = engine.get_rendering_snapshot()

    assert snapshot.scene_revision == (
        engine.get_scene_revision()
    )


def test_snapshot_body_count(engine):

    snapshot = engine.get_rendering_snapshot()

    info = engine.get_model_info()

    assert (
        snapshot.body_count
        == info.body_count
    )


def test_snapshot_initial_time(engine):

    snapshot = engine.get_rendering_snapshot()

    assert snapshot.simulation_time == 0.0

    assert snapshot.step_count == 0


def test_snapshot_positions(engine):

    state = engine.get_state()

    snapshot = engine.get_rendering_snapshot()

    np.testing.assert_allclose(

        snapshot.body_positions.to_numpy(),

        state.body_positions,

        atol=1e-6,
    )


def test_snapshot_orientations(engine):

    state = engine.get_state()

    snapshot = engine.get_rendering_snapshot()

    np.testing.assert_allclose(

        snapshot.body_orientations.to_numpy(),

        state.body_orientations,

        atol=1e-6,
    )


def test_snapshot_after_step(engine):

    engine.step(100)

    snapshot = engine.get_rendering_snapshot()

    assert snapshot.step_count == 100

    assert snapshot.simulation_time == (
        pytest.approx(
            100 * engine.get_model_info().timestep
        )
    )


def test_snapshot_after_reset(engine):

    initial = engine.get_rendering_snapshot()

    engine.step(100)

    engine.reset()

    restored = engine.get_rendering_snapshot()

    assert restored.simulation_time == 0.0

    assert restored.step_count == 0

    np.testing.assert_allclose(

        initial.body_positions.to_numpy(),

        restored.body_positions.to_numpy(),

        atol=1e-6,
    )

    np.testing.assert_allclose(

        initial.body_orientations.to_numpy(),

        restored.body_orientations.to_numpy(),

        atol=1e-6,
    )


def test_revision_preserved_after_reset(engine):

    revision = engine.get_scene_revision()

    engine.step(10)

    engine.reset()

    assert revision == (
        engine.get_scene_revision()
    )


def test_assets_preserved_after_reset(engine):

    manifest = engine.get_asset_manifest()

    engine.step(10)

    engine.reset()

    assert manifest is (
        engine.get_asset_manifest()
    )


def test_snapshot_independence(engine):

    snapshot = engine.get_rendering_snapshot()

    positions = (
        snapshot.body_positions
        .to_numpy()
        .copy()
    )

    orientations = (
        snapshot.body_orientations
        .to_numpy()
        .copy()
    )

    engine.step(100)

    np.testing.assert_array_equal(

        snapshot.body_positions.to_numpy(),

        positions,
    )

    np.testing.assert_array_equal(

        snapshot.body_orientations.to_numpy(),

        orientations,
    )


def test_snapshot_payload(engine):

    snapshot = engine.get_rendering_snapshot()

    expected = snapshot.body_count * 28

    assert snapshot.byte_count == expected

    assert (
        snapshot.packed_transforms().byte_count
        == expected
    )


def test_lazy_rendering_initialisation(engine):

    # Internal implementation test:
    # ensure headless operation does not load assets.

    backend = engine._physics

    assert backend._rendering_scene is None

    engine.step(10)

    assert backend._rendering_scene is None

    engine.get_rendering_metadata()

    assert backend._rendering_scene is not None


def test_rendering_does_not_modify_state(engine):

    before = engine.get_state()

    engine.get_rendering_metadata()

    engine.get_asset_manifest()

    engine.get_rendering_snapshot()

    after = engine.get_state()

    np.testing.assert_array_equal(
        before.qpos,
        after.qpos,
    )

    np.testing.assert_array_equal(
        before.qvel,
        after.qvel,
    )

    np.testing.assert_array_equal(
        before.ctrl,
        after.ctrl,
    )

    assert before.time == after.time


def test_geometry_references_valid_bodies(engine):

    metadata = engine.get_rendering_metadata()

    snapshot = engine.get_rendering_snapshot()

    for geometry in metadata.geometries:

        assert (
            0 <= geometry.body_id
            < snapshot.body_count
        )
