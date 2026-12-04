from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from robotsim.rendering import (
    RenderingError,
    create_rendering_snapshot,
)


@pytest.fixture
def positions():

    return np.array([

        [0.0, 0.0, 0.0],

        [1.0, 2.0, 3.0],

        [-1.0, 0.5, 0.2],
    ])


@pytest.fixture
def orientations():

    return np.array([

        [0.0, 0.0, 0.0, 1.0],

        [0.0, 0.0, 1.0, 0.0],

        [0.0, 1.0, 0.0, 0.0],
    ])


@pytest.fixture
def snapshot(
    positions,
    orientations,
):

    return create_rendering_snapshot(

        scene_revision="test_revision",

        simulation_time=1.0,

        step_count=500,

        status="paused",

        body_positions=positions,

        body_orientations=orientations,
    )


def test_scene_revision(snapshot):

    assert (
        snapshot.scene_revision
        == "test_revision"
    )


def test_simulation_time(snapshot):

    assert snapshot.simulation_time == 1.0


def test_step_count(snapshot):

    assert snapshot.step_count == 500


def test_status(snapshot):

    assert snapshot.status == "paused"


def test_body_count(snapshot):

    assert snapshot.body_count == 3


def test_position_shape(snapshot):

    assert (
        snapshot.body_positions.shape
        == (3, 3)
    )


def test_orientation_shape(snapshot):

    assert (
        snapshot.body_orientations.shape
        == (3, 4)
    )


def test_position_values(
    snapshot,
    positions,
):

    np.testing.assert_allclose(

        snapshot.body_positions.to_numpy(),

        positions,
    )


def test_orientation_values(
    snapshot,
    orientations,
):

    np.testing.assert_allclose(

        snapshot.body_orientations.to_numpy(),

        orientations,
    )


def test_float32(snapshot):

    assert (
        snapshot.body_positions.to_numpy().dtype
        == np.dtype("<f4")
    )

    assert (
        snapshot.body_orientations.to_numpy().dtype
        == np.dtype("<f4")
    )


def test_byte_count(snapshot):

    assert snapshot.byte_count == 3 * 7 * 4


def test_body_position(snapshot):

    assert snapshot.get_body_position(1) == (
        1.0, 2.0, 3.0
    )


def test_body_orientation(snapshot):

    assert snapshot.get_body_orientation(1) == (
        0.0, 0.0, 1.0, 0.0
    )


def test_invalid_body_id(snapshot):

    with pytest.raises(KeyError):

        snapshot.get_body_position(3)


def test_negative_body_id(snapshot):

    with pytest.raises(KeyError):

        snapshot.get_body_orientation(-1)


def test_immutable_snapshot(snapshot):

    with pytest.raises(FrozenInstanceError):

        snapshot.step_count = 1000


def test_readonly_positions(snapshot):

    assert not (
        snapshot.body_positions
        .to_numpy()
        .flags.writeable
    )


def test_readonly_orientations(snapshot):

    assert not (
        snapshot.body_orientations
        .to_numpy()
        .flags.writeable
    )


def test_independent_storage(
    snapshot,
    positions,
    orientations,
):

    positions[:] = 100.0

    orientations[:] = 0.0

    assert snapshot.get_body_position(1) == (
        1.0, 2.0, 3.0
    )

    assert snapshot.get_body_orientation(1) == (
        0.0, 0.0, 1.0, 0.0
    )


def test_packed_shape(snapshot):

    packed = snapshot.packed_transforms()

    assert packed.shape == (3, 7)


def test_packed_values(snapshot):

    packed = (
        snapshot.packed_transforms()
        .to_numpy()
    )

    np.testing.assert_array_equal(

        packed[:, :3],

        snapshot.body_positions.to_numpy(),
    )

    np.testing.assert_array_equal(

        packed[:, 3:],

        snapshot.body_orientations.to_numpy(),
    )


def test_packed_byte_count(snapshot):

    assert (
        snapshot.packed_transforms().byte_count
        == snapshot.byte_count
    )


@pytest.mark.parametrize(
    "override",
    [

        {"scene_revision": ""},

        {"simulation_time": -1.0},

        {"simulation_time": float("nan")},

        {"step_count": -1},

        {"step_count": True},

        {"step_count": 1.5},

        {"body_positions": np.zeros((3, 2))},

        {"body_orientations": np.zeros((3, 3))},

        {"body_positions": np.zeros((2, 3))},

        {"body_positions": np.full((3, 3), np.nan)},

        {"body_positions": np.full((3, 3), np.inf)},

        {"body_orientations": np.zeros((3, 4))},

        {"body_orientations": np.full((3, 4), np.nan)},
    ],
)
def test_invalid_snapshot(
    positions,
    orientations,
    override,
):

    arguments = {

        "scene_revision": "test",

        "simulation_time": 0.0,

        "step_count": 0,

        "status": "ready",

        "body_positions": positions,

        "body_orientations": orientations,
    }

    arguments.update(override)

    with pytest.raises(RenderingError):

        create_rendering_snapshot(
            **arguments
        )
