from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import (
    SimulationEngine,
    LifecycleError,
)

from robotsim.entities import (
    EntityType,
    EntityNotFoundError,
    EntityTypeError,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():

    config = ConfigLoader(ROOT).load(
        "configs/multi_robot.yaml"
    )

    config.simulation.mode = "fixed_step"

    return config


@pytest.fixture
def engine(config):

    with SimulationEngine(config) as engine:

        yield engine


def test_scene_name(engine):

    assert engine.scene.name == "multi_robot_workspace"


def test_robot_names(engine):

    assert engine.robot_names == (
        "panda_1",
        "panda_2",
        "ur5e_1",
    )


def test_robot_count(engine):

    assert len(engine.robots) == 3


def test_entity_count(engine):

    assert engine.scene.entity_count == 6


def test_model_dimensions(engine):

    info = engine.get_model_info()

    assert info.body_count == 31
    assert info.joint_count == 25
    assert info.position_count == 31
    assert info.dof_count == 30
    assert info.actuator_count == 22


def test_ambiguous_robot_property(engine):

    with pytest.raises(LifecycleError):

        _ = engine.robot


def test_unknown_robot(engine):

    with pytest.raises(EntityNotFoundError):

        engine.get_robot("missing")


def test_object_not_robot(engine):

    with pytest.raises(EntityTypeError):

        engine.get_robot("cube_1")


def test_robot_lookup_identity(engine):

    first = engine.get_robot("panda_1")

    second = engine.get_robot("panda_1")

    assert first is second


def test_local_joint_names(engine):

    panda = engine.get_robot("panda_2")

    assert "joint1" in panda.joint_names

    assert "panda_2/joint1" not in panda.joint_names


def test_local_actuator_names(engine):

    panda = engine.get_robot("panda_2")

    assert "actuator1" in panda.actuator_names


def test_robot_state_isolation(engine):

    panda = engine.get_robot("panda_1")

    state = panda.get_state()

    assert len(state.joints) == 9

    assert len(state.actuators) == 8

    assert "shoulder_pan_joint" not in state.joints


def test_position_controllable_joints(engine):

    assert len(
        engine.get_robot(
            "panda_1"
        ).controllable_joint_names
    ) == 7

    assert len(
        engine.get_robot(
            "ur5e_1"
        ).controllable_joint_names
    ) == 6


def test_global_joint_addresses(engine):

    first = engine.get_robot("panda_1")

    second = engine.get_robot("panda_2")

    assert (
        first.metadata.get_joint("joint1").qpos_address
        !=
        second.metadata.get_joint("joint1").qpos_address
    )


def test_initial_home_positions(engine):

    for name in ("panda_1", "panda_2"):

        panda = engine.get_robot(name)

        assert panda.get_joint_position(
            "joint4"
        ) == pytest.approx(-1.57079)

        assert panda.get_joint_position(
            "finger_joint1"
        ) == pytest.approx(0.04)

        assert panda.get_actuator_control(
            "actuator8"
        ) == pytest.approx(255.0)

    ur5e = engine.get_robot("ur5e_1")

    assert ur5e.get_joint_position(
        "shoulder_pan_joint"
    ) == pytest.approx(-1.5708)


@pytest.mark.parametrize(
    "name,position",
    [
        ("panda_1", (0.0, -1.5, 0.0)),
        ("panda_2", (0.0, 1.5, 0.0)),
        ("ur5e_1", (2.0, 0.0, 0.0)),
        ("cube_1", (-1.0, 0.0, 0.5)),
    ],
)
def test_entity_initial_position(
    engine,
    name,
    position,
):

    pose = engine.get_entity_pose(name)

    np.testing.assert_allclose(
        pose["position"],
        position,
        atol=1e-9,
    )


def test_independent_joint_command(engine):

    before = engine.get_state().ctrl.copy()

    panda = engine.get_robot("panda_2")

    panda.set_joint_position(
        "joint1",
        0.2,
    )

    after = engine.get_state().ctrl

    changed = np.flatnonzero(
        before != after
    )

    actuator = panda.metadata.get_actuator(
        "actuator1"
    )

    assert changed.tolist() == [actuator.id]


def test_independent_gripper_command(engine):

    first = engine.get_robot("panda_1")

    second = engine.get_robot("panda_2")

    first.set_actuator_control(
        "actuator8",
        128.0,
    )

    assert first.get_actuator_control(
        "actuator8"
    ) == pytest.approx(128.0)

    assert second.get_actuator_control(
        "actuator8"
    ) == pytest.approx(255.0)


def test_concurrent_robot_commands(engine):

    first = engine.get_robot("panda_1")

    second = engine.get_robot("panda_2")

    with ThreadPoolExecutor(max_workers=2) as executor:

        a = executor.submit(
            first.set_joint_position,
            "joint1",
            0.3,
        )

        b = executor.submit(
            second.set_joint_position,
            "joint1",
            -0.2,
        )

        a.result()

        b.result()

    assert first.get_actuator_control(
        "actuator1"
    ) == pytest.approx(0.3)

    assert second.get_actuator_control(
        "actuator1"
    ) == pytest.approx(-0.2)


def test_independent_robot_motion(engine):

    first = engine.get_robot("panda_1")

    second = engine.get_robot("panda_2")

    first.set_joint_position(
        "joint1",
        0.3,
    )

    second.set_joint_position(
        "joint1",
        -0.2,
    )

    engine.step(1000)

    assert first.get_joint_position(
        "joint1"
    ) == pytest.approx(0.3, abs=0.03)

    assert second.get_joint_position(
        "joint1"
    ) == pytest.approx(-0.2, abs=0.03)


def test_dynamic_object(engine):

    engine.step(1000)

    position = engine.get_entity_pose(
        "cube_1"
    )["position"]

    assert position[2] == pytest.approx(
        0.05,
        abs=0.02,
    )


def test_floating_joint_dimensions(engine):

    metadata = engine.get_model_metadata()

    joint = metadata.get_joint(
        "cube_1/free_joint"
    )

    assert joint.position_count == 7

    assert joint.dof_count == 6


def test_hold_position_isolation(engine):

    first = engine.get_robot("panda_1")

    second = engine.get_robot("panda_2")

    second.set_joint_position(
        "joint1",
        0.4,
    )

    first.hold_position()

    assert second.get_actuator_control(
        "actuator1"
    ) == pytest.approx(0.4)


def test_combined_reset(engine):

    initial = engine.get_state()

    engine.get_robot(
        "panda_1"
    ).set_joint_position(
        "joint1",
        0.3,
    )

    engine.step(1000)

    engine.reset()

    restored = engine.get_state()

    np.testing.assert_allclose(
        restored.qpos,
        initial.qpos,
    )

    np.testing.assert_allclose(
        restored.qvel,
        initial.qvel,
    )

    np.testing.assert_allclose(
        restored.ctrl,
        initial.ctrl,
    )

    assert restored.time == 0.0

    assert engine.step_count == 0


def test_robot_reference_survives_reset(engine):

    panda = engine.get_robot("panda_1")

    engine.reset()

    assert engine.get_robot("panda_1") is panda

    panda.set_joint_position(
        "joint1",
        0.2,
    )

    assert panda.get_actuator_control(
        "actuator1"
    ) == pytest.approx(0.2)


def test_legacy_scene_interface():

    config = ConfigLoader(ROOT).load()

    with SimulationEngine(config) as engine:

        assert len(engine.robots) == 1

        assert engine.robot is engine.get_robot(
            config.robot.name
        )

        assert engine.scene.count(
            EntityType.ROBOT
        ) == 1


def test_static_object(config):

    config.scene.objects[0].dynamic = False

    with SimulationEngine(config) as engine:

        initial = engine.get_entity_pose(
            "cube_1"
        )

        engine.step(1000)

        final = engine.get_entity_pose(
            "cube_1"
        )

        np.testing.assert_allclose(
            final["position"],
            initial["position"],
        )

        assert engine.get_model_info().dof_count == 24


def test_rotated_robot_mount(config):

    angle = np.pi / 2.0

    config.scene.robots[0].orientation = (
        0.0,
        0.0,
        np.sin(angle / 2.0),
        np.cos(angle / 2.0),
    )

    with SimulationEngine(config) as engine:

        orientation = np.asarray(
            engine.get_entity_pose(
                "panda_1"
            )["orientation"]
        )

        expected = np.asarray(
            config.scene.robots[0].orientation
        )

        # q and -q represent the same rotation.

        assert abs(
            np.dot(orientation, expected)
        ) == pytest.approx(1.0, abs=1e-8)


def test_empty_robot_scene(config):

    config.scene.robots.clear()

    with SimulationEngine(config) as engine:

        assert engine.robot_names == ()

        assert engine.scene.count(
            EntityType.ROBOT
        ) == 0

        with pytest.raises(LifecycleError):

            _ = engine.robot

        engine.step(1000)

        assert engine.get_entity_pose(
            "cube_1"
        )["position"][2] == pytest.approx(
            0.05,
            abs=0.02,
        )
