from dataclasses import replace
from pathlib import Path

import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine

from robotsim.physics import ActuatorCapability

from robotsim.robots import (
    ActuatorMapper,
    AmbiguousActuatorError,
    UnsupportedControlError,
)

from robotsim.robots.actuator_mapping import (
    create_position_mapping,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(
    params=[
        ("configs/simulation.yaml", 7),
        ("configs/ur5e.yaml", 6),
    ]
)
def robot_data(request):

    config_path, count = request.param

    config = ConfigLoader(ROOT).load(
        config_path
    )

    config.simulation.mode = "fixed_step"

    with SimulationEngine(config) as engine:

        yield engine.robot, count


def test_controllable_joint_count(robot_data):

    robot, count = robot_data

    assert len(
        robot.controllable_joint_names
    ) == count


def test_position_capability(robot_data):

    robot, _ = robot_data

    mapper = ActuatorMapper(
        robot.metadata
    )

    for name in robot.controllable_joint_names:

        mapping = mapper.get_position_mapping(
            name
        )

        assert (
            mapping.actuator.capability
            == ActuatorCapability.POSITION
        )


def test_standard_position_mapping(robot_data):

    robot, _ = robot_data

    mapper = ActuatorMapper(
        robot.metadata
    )

    for name in robot.controllable_joint_names:

        mapping = mapper.get_position_mapping(
            name
        )

        assert mapping.scale == pytest.approx(
            1.0
        )

        assert mapping.offset == pytest.approx(
            0.0
        )


def test_mapping_round_trip(robot_data):

    robot, _ = robot_data

    mapper = ActuatorMapper(
        robot.metadata
    )

    for name in robot.controllable_joint_names:

        mapping = mapper.get_position_mapping(
            name
        )

        position = 0.25

        control = mapping.to_control(
            position
        )

        restored = mapping.to_position(
            control
        )

        assert restored == pytest.approx(
            position
        )


def test_scaled_mapping(robot_data):

    robot, _ = robot_data

    mapper = ActuatorMapper(
        robot.metadata
    )

    original = mapper.get_position_mapping(
        robot.controllable_joint_names[0]
    )

    actuator = replace(
        original.actuator,

        gear=(
            2.0,
            *original.actuator.gear[1:],
        ),
    )

    mapping = create_position_mapping(
        original.joint,
        actuator,
    )

    assert mapping is not None

    assert mapping.scale == pytest.approx(
        2.0
    )

    assert mapping.to_control(
        0.25
    ) == pytest.approx(0.5)


def test_reversed_mapping(robot_data):

    robot, _ = robot_data

    mapper = ActuatorMapper(
        robot.metadata
    )

    original = mapper.get_position_mapping(
        robot.controllable_joint_names[0]
    )

    actuator = replace(
        original.actuator,

        gear=(
            -2.0,
            *original.actuator.gear[1:],
        ),
    )

    mapping = create_position_mapping(
        original.joint,
        actuator,
    )

    assert mapping is not None

    assert mapping.scale == pytest.approx(
        -2.0
    )


def test_offset_mapping(robot_data):

    robot, _ = robot_data

    mapper = ActuatorMapper(
        robot.metadata
    )

    original = mapper.get_position_mapping(
        robot.controllable_joint_names[0]
    )

    gain = original.actuator.gain_parameters[0]

    actuator = replace(
        original.actuator,

        bias_parameters=(
            -0.2 * gain,
            *original.actuator.bias_parameters[1:],
        ),
    )

    mapping = create_position_mapping(
        original.joint,
        actuator,
    )

    assert mapping is not None

    assert mapping.offset == pytest.approx(
        0.2
    )


def test_ambiguous_mapping(robot_data):

    robot, _ = robot_data

    mapper = ActuatorMapper(
        robot.metadata
    )

    name = robot.controllable_joint_names[0]

    original = mapper.get_position_mapping(
        name
    )

    duplicate = replace(
        original.actuator,

        id=len(robot.metadata.actuators),

        name="duplicate_actuator",
    )

    metadata = replace(
        robot.metadata,

        actuators=(
            *robot.metadata.actuators,
            duplicate,
        ),
    )

    mapper = ActuatorMapper(metadata)

    assert name not in (
        mapper.controllable_joint_names
    )

    with pytest.raises(AmbiguousActuatorError):

        mapper.get_position_mapping(name)


def test_panda_gripper_not_directly_controllable():

    config = ConfigLoader(ROOT).load()

    with SimulationEngine(config) as engine:

        robot = engine.robot

        assert "finger_joint1" not in (
            robot.controllable_joint_names
        )

        assert "finger_joint2" not in (
            robot.controllable_joint_names
        )

        mapper = ActuatorMapper(
            robot.metadata
        )

        with pytest.raises(UnsupportedControlError):

            mapper.get_position_mapping(
                "finger_joint1"
            )