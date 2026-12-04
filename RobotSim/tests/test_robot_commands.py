from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine

from robotsim.robots import (
    ActuatorLimitError,
    ActuatorMapper,
    JointLimitError,
    RobotCommandError,
    UnsupportedControlError,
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


def get_target(
    robot,
    name,
):

    current = robot.get_joint_position(
        name
    )

    joint = robot.metadata.get_joint(
        name
    )

    target = current + 0.1

    if joint.position_range is not None:

        lower, upper = joint.position_range

        if target > upper:
            target = current - 0.1

        assert lower <= target <= upper

    return target


def test_single_joint_command(engine):

    robot = engine.robot

    name = robot.controllable_joint_names[0]

    target = get_target(robot, name)

    mapper = ActuatorMapper(
        robot.metadata
    )

    mapping = mapper.get_position_mapping(
        name
    )

    robot.set_joint_position(
        name,
        target,
    )

    assert robot.get_actuator_control(
        mapping.actuator.name
    ) == pytest.approx(
        mapping.to_control(target)
    )


def test_multiple_joint_commands(engine):

    robot = engine.robot

    mapper = ActuatorMapper(
        robot.metadata
    )

    commands = {
        name: get_target(robot, name)

        for name in (
            robot.controllable_joint_names
        )
    }

    robot.set_joint_positions(commands)

    for name, target in commands.items():

        mapping = mapper.get_position_mapping(
            name
        )

        assert robot.get_actuator_control(
            mapping.actuator.name
        ) == pytest.approx(
            mapping.to_control(target)
        )


def test_partial_command_preserves_control(engine):

    robot = engine.robot

    mapper = ActuatorMapper(
        robot.metadata
    )

    name = robot.controllable_joint_names[0]

    mapping = mapper.get_position_mapping(
        name
    )

    expected = engine.get_state().ctrl.copy()

    target = get_target(robot, name)

    expected[mapping.actuator.id] = (
        mapping.to_control(target)
    )

    robot.set_joint_position(
        name,
        target,
    )

    np.testing.assert_allclose(
        engine.get_state().ctrl,

        expected,
    )


def test_joint_limit_rejection(engine):

    robot = engine.robot

    joint = next(
        joint

        for joint in robot.metadata.joints

        if (
            joint.name
            in robot.controllable_joint_names

            and joint.position_range
            is not None
        )
    )

    with pytest.raises(JointLimitError):

        robot.set_joint_position(
            joint.name,

            joint.position_range[1] + 1.0,
        )


def test_actuator_limit_rejection(engine):

    robot = engine.robot

    actuator = next(
        actuator

        for actuator in robot.metadata.actuators

        if actuator.control_range is not None
    )

    with pytest.raises(ActuatorLimitError):

        robot.set_actuator_control(
            actuator.name,

            actuator.control_range[1] + 1.0,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.5",
    ],
)
def test_invalid_command(engine, value):

    robot = engine.robot

    name = robot.controllable_joint_names[0]

    with pytest.raises(RobotCommandError):

        robot.set_joint_position(
            name,
            value,
        )


def test_unknown_joint_command(engine):

    with pytest.raises(KeyError):

        engine.robot.set_joint_position(
            "unknown_joint",
            0.1,
        )


def test_unknown_actuator_command(engine):

    with pytest.raises(KeyError):

        engine.robot.set_actuator_control(
            "unknown_actuator",
            0.1,
        )


def test_atomic_command_rejection(engine):

    robot = engine.robot

    name = robot.controllable_joint_names[0]

    initial = engine.get_state().ctrl.copy()

    with pytest.raises(KeyError):

        robot.set_joint_positions({
            name: get_target(robot, name),

            "unknown_joint": 0.1,
        })

    np.testing.assert_array_equal(
        engine.get_state().ctrl,

        initial,
    )


def test_native_actuator_command(engine):

    robot = engine.robot

    actuator = robot.metadata.actuators[0]

    current = robot.get_actuator_control(
        actuator.name
    )

    target = current + 0.05

    if actuator.control_range is not None:

        lower, upper = actuator.control_range

        if target > upper:
            target = current - 0.05

        assert lower <= target <= upper

    robot.set_actuator_control(
        actuator.name,
        target,
    )

    assert robot.get_actuator_control(
        actuator.name
    ) == pytest.approx(target)


def test_hold_position(engine):

    robot = engine.robot

    mapper = ActuatorMapper(
        robot.metadata
    )

    positions = robot.get_joint_positions()

    robot.hold_position()

    for name in robot.controllable_joint_names:

        mapping = mapper.get_position_mapping(
            name
        )

        expected = mapping.to_control(
            positions[name]
        )

        assert robot.get_actuator_control(
            mapping.actuator.name
        ) == pytest.approx(expected)


def test_concurrent_commands(engine):

    robot = engine.robot

    mapper = ActuatorMapper(
        robot.metadata
    )

    first, second = (
        robot.controllable_joint_names[:2]
    )

    targets = {
        first: get_target(robot, first),

        second: get_target(robot, second),
    }

    barrier = Barrier(2)

    def command(name):

        barrier.wait(timeout=5.0)

        robot.set_joint_position(
            name,
            targets[name],
        )

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        task1 = executor.submit(
            command,
            first,
        )

        task2 = executor.submit(
            command,
            second,
        )

        task1.result(timeout=5.0)

        task2.result(timeout=5.0)

    for name, target in targets.items():

        mapping = mapper.get_position_mapping(
            name
        )

        assert robot.get_actuator_control(
            mapping.actuator.name
        ) == pytest.approx(
            mapping.to_control(target)
        )


def test_panda_gripper_native_control():

    config = ConfigLoader(ROOT).load()

    with SimulationEngine(config) as engine:

        robot = engine.robot

        robot.set_actuator_control(
            "actuator8",
            128.0,
        )

        assert robot.get_actuator_control(
            "actuator8"
        ) == pytest.approx(128.0)


def test_panda_finger_command_rejected():

    config = ConfigLoader(ROOT).load()

    with SimulationEngine(config) as engine:

        with pytest.raises(UnsupportedControlError):

            engine.robot.set_joint_position(
                "finger_joint1",
                0.02,
            )