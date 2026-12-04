from pathlib import Path

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import (
    LifecycleError,
    SimulationEngine,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(
    params=[
        "configs/simulation.yaml",
        "configs/ur5e.yaml",
    ]
)
def engine(request):

    config = ConfigLoader(ROOT).load(
        request.param
    )

    config.simulation.mode = "fixed_step"

    with SimulationEngine(config) as engine:

        yield engine


def test_robot_name(engine):

    assert engine.robot.name == (
        engine.get_model_info().name
    )


def test_robot_cached(engine):

    assert engine.robot is engine.robot


def test_joint_names(engine):

    assert engine.robot.joint_names == (
        engine.get_model_info().joint_names
    )


def test_actuator_names(engine):

    assert engine.robot.actuator_names == (
        engine.get_model_info().actuator_names
    )


def test_body_names(engine):

    assert engine.robot.body_names == (
        engine.get_model_info().body_names
    )


def test_named_state_dimensions(engine):

    robot = engine.robot

    state = robot.get_state()

    assert len(state.joints) == len(
        robot.joint_names
    )

    assert len(state.actuators) == len(
        robot.actuator_names
    )

    assert len(state.bodies) == len(
        robot.body_names
    )


def test_joint_positions(engine):

    robot = engine.robot

    raw = engine.get_state()

    positions = robot.get_joint_positions()

    for joint in robot.metadata.joints:

        if joint.is_scalar:

            assert positions[joint.name] == (
                pytest.approx(
                    raw.qpos[
                        joint.qpos_address
                    ]
                )
            )


def test_joint_velocities(engine):

    robot = engine.robot

    raw = engine.get_state()

    velocities = robot.get_joint_velocities()

    for joint in robot.metadata.joints:

        if joint.is_scalar:

            assert velocities[joint.name] == (
                pytest.approx(
                    raw.qvel[
                        joint.qvel_address
                    ]
                )
            )


def test_actuator_controls(engine):

    robot = engine.robot

    raw = engine.get_state()

    for actuator in robot.metadata.actuators:

        assert robot.get_actuator_control(
            actuator.name
        ) == pytest.approx(
            raw.ctrl[actuator.id]
        )


def test_body_pose(engine):

    robot = engine.robot

    raw = engine.get_state()

    for body in robot.metadata.bodies:

        pose = robot.get_body_pose(
            body.name
        )

        np.testing.assert_allclose(
            pose.position,

            raw.body_positions[body.id],
        )

        np.testing.assert_allclose(
            pose.orientation,

            raw.body_orientations[body.id],
        )


def test_state_immutable(engine):

    state = engine.robot.get_state()

    with pytest.raises(TypeError):

        state.joints["invalid"] = None


def test_state_snapshot(engine):

    robot = engine.robot

    first = robot.get_state()

    engine.step(100)

    second = robot.get_state()

    assert first.time == 0.0

    assert second.time == pytest.approx(
        100 * engine.timestep
    )


def test_unknown_joint(engine):

    with pytest.raises(KeyError):

        engine.robot.get_joint_position(
            "unknown_joint"
        )


def test_unknown_actuator(engine):

    with pytest.raises(KeyError):

        engine.robot.get_actuator_control(
            "unknown_actuator"
        )


def test_unknown_body(engine):

    with pytest.raises(KeyError):

        engine.robot.get_body_pose(
            "unknown_body"
        )


def test_robot_after_close(engine):

    robot = engine.robot

    engine.close()

    with pytest.raises(LifecycleError):

        robot.get_state()