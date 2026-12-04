from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader

from robotsim.physics import (
    JointType,
    TransmissionType,
    create_physics_backend,
)


ROOT = Path(__file__).resolve().parents[1]


CONFIGS = [
    "configs/simulation.yaml",
    "configs/ur5e.yaml",
]


@pytest.fixture(params=CONFIGS)
def backend(request):

    config = ConfigLoader(ROOT).load(
        request.param
    )

    physics = create_physics_backend(config)

    try:
        yield physics

    finally:
        physics.close()


def test_metadata_dimensions(backend):

    info = backend.get_model_info()
    metadata = backend.get_model_metadata()

    assert len(metadata.joints) == info.joint_count

    assert (
        len(metadata.actuators)
        == info.actuator_count
    )

    assert len(metadata.bodies) == info.body_count


def test_joint_names(backend):

    info = backend.get_model_info()
    metadata = backend.get_model_metadata()

    names = tuple(
        joint.name
        for joint in metadata.joints
    )

    assert names == info.joint_names


def test_actuator_names(backend):

    info = backend.get_model_info()
    metadata = backend.get_model_metadata()

    names = tuple(
        actuator.name
        for actuator in metadata.actuators
    )

    assert names == info.actuator_names


def test_body_names(backend):

    info = backend.get_model_info()
    metadata = backend.get_model_metadata()

    names = tuple(
        body.name
        for body in metadata.bodies
    )

    assert names == info.body_names


def test_position_dimensions(backend):

    info = backend.get_model_info()
    metadata = backend.get_model_metadata()

    assert sum(
        joint.position_count
        for joint in metadata.joints
    ) == info.position_count


def test_velocity_dimensions(backend):

    info = backend.get_model_info()
    metadata = backend.get_model_metadata()

    assert sum(
        joint.dof_count
        for joint in metadata.joints
    ) == info.dof_count


def test_joint_lookup(backend):

    metadata = backend.get_model_metadata()

    for joint in metadata.joints:

        assert (
            metadata.get_joint(joint.name)
            == joint
        )


def test_actuator_lookup(backend):

    metadata = backend.get_model_metadata()

    for actuator in metadata.actuators:

        assert (
            metadata.get_actuator(actuator.name)
            == actuator
        )


def test_body_lookup(backend):

    metadata = backend.get_model_metadata()

    for body in metadata.bodies:

        assert (
            metadata.get_body(body.name)
            == body
        )


def test_unknown_joint(backend):

    metadata = backend.get_model_metadata()

    with pytest.raises(KeyError):

        metadata.get_joint(
            "nonexistent_joint"
        )


def test_unknown_actuator(backend):

    metadata = backend.get_model_metadata()

    with pytest.raises(KeyError):

        metadata.get_actuator(
            "nonexistent_actuator"
        )


def test_metadata_cached(backend):

    first = backend.get_model_metadata()

    second = backend.get_model_metadata()

    assert first is second


def test_metadata_immutable(backend):

    metadata = backend.get_model_metadata()

    with pytest.raises(FrozenInstanceError):

        metadata.name = "modified"


def test_body_hierarchy(backend):

    metadata = backend.get_model_metadata()

    assert metadata.bodies[0].parent_id is None

    for body in metadata.bodies[1:]:

        assert body.parent_id is not None

        assert 0 <= body.parent_id < len(
            metadata.bodies
        )

        assert body.parent_id != body.id

        parent = metadata.bodies[
            body.parent_id
        ]

        assert body.parent_name == parent.name


def test_body_quaternions(backend):

    metadata = backend.get_model_metadata()

    for body in metadata.bodies:

        assert np.isclose(
            np.linalg.norm(body.orientation),
            1.0,
        )


def test_direct_joint_transmissions(backend):

    metadata = backend.get_model_metadata()

    for actuator in metadata.actuators:

        if actuator.transmission in (
            TransmissionType.JOINT,
            TransmissionType.JOINT_IN_PARENT,
        ):

            assert actuator.joint_id is not None

            joint = metadata.get_joint(
                actuator.joint_name
            )

            assert joint.id == actuator.joint_id

            assert actuator in (
                metadata.get_joint_actuators(
                    joint.name
                )
            )


def test_home_keyframe_exists(backend):

    metadata = backend.get_model_metadata()

    keyframe = metadata.get_keyframe("home")

    assert keyframe.name == "home"


def test_initial_keyframe_positions(backend):

    metadata = backend.get_model_metadata()

    state = backend.get_state()

    home = metadata.get_keyframe("home")

    np.testing.assert_allclose(
        state.qpos,
        home.qpos,
    )


def test_initial_keyframe_control(backend):

    metadata = backend.get_model_metadata()

    state = backend.get_state()

    home = metadata.get_keyframe("home")

    np.testing.assert_allclose(
        state.ctrl,
        home.control,
    )


def test_initial_joint_limits(backend):

    metadata = backend.get_model_metadata()

    state = backend.get_state()

    for joint in metadata.joints:

        if (
            not joint.is_scalar
            or joint.position_range is None
        ):
            continue

        position = state.qpos[
            joint.qpos_address
        ]

        lower, upper = joint.position_range

        assert (
            lower - 1e-9
            <= position
            <= upper + 1e-9
        )


def test_reset_to_home(backend):

    metadata = backend.get_model_metadata()

    home = metadata.get_keyframe("home")

    backend.step(100)

    backend.reset()

    state = backend.get_state()

    assert state.time == 0.0

    np.testing.assert_allclose(
        state.qpos,
        home.qpos,
    )

    np.testing.assert_allclose(
        state.qvel,
        home.qvel,
    )

    np.testing.assert_allclose(
        state.ctrl,
        home.control,
    )


def test_panda_gripper_metadata():

    config = ConfigLoader(ROOT).load()

    backend = create_physics_backend(config)

    try:

        metadata = backend.get_model_metadata()

        finger1 = metadata.get_joint(
            "finger_joint1"
        )

        finger2 = metadata.get_joint(
            "finger_joint2"
        )

        gripper = metadata.get_actuator(
            "actuator8"
        )

        assert finger1.type == JointType.PRISMATIC

        assert finger2.type == JointType.PRISMATIC

        assert (
            gripper.transmission
            == TransmissionType.TENDON
        )

        assert gripper.joint_id is None

        assert gripper.control_range == (
            0.0,
            255.0,
        )

    finally:

        backend.close()


def test_invalid_initial_keyframe():

    config = ConfigLoader(ROOT).load()

    config.robot.initial_keyframe = (
        "nonexistent_keyframe"
    )

    with pytest.raises(
        ValueError,
        match="Unknown initial keyframe",
    ):

        create_physics_backend(config)


def test_default_initialisation():

    config = ConfigLoader(ROOT).load()

    config.robot.initial_keyframe = None

    backend = create_physics_backend(config)

    try:

        state = backend.get_state()

        metadata = backend.get_model_metadata()

        expected = np.zeros_like(state.qpos)

        for joint in metadata.joints:

            start = joint.qpos_address

            end = start + joint.position_count

            expected[start:end] = (
                joint.default_position
            )

        np.testing.assert_allclose(
            state.qpos,
            expected,
        )

    finally:

        backend.close()
