from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import pytest

from robotsim.physics.mujoco_metadata import (
    extract_model_metadata,
)

from robotsim.kinematics import (
    Pose,
    pose_to_matrix,
    InvalidConfigurationError,
    UnknownFrameError,
)

from robotsim.kinematics.mujoco_backend import (
    MuJoCoKinematicsContext,
)


PLANAR_ROBOT_XML = """
<mujoco model="planar_robot">

    <compiler angle="radian"/>

    <option gravity="0 0 0"/>

    <worldbody>

        <body name="base">

            <body name="link1">

                <joint
                    name="joint1"
                    type="hinge"
                    axis="0 0 1"
                    limited="true"
                    range="-3.141592653589793 3.141592653589793"
                />

                <geom
                    type="capsule"
                    fromto="0 0 0 1 0 0"
                    size="0.03"
                    mass="1"
                />

                <body name="link2" pos="1 0 0">

                    <joint
                        name="joint2"
                        type="hinge"
                        axis="0 0 1"
                        limited="true"
                        range="-3.141592653589793 3.141592653589793"
                    />

                    <geom
                        type="capsule"
                        fromto="0 0 0 0.5 0 0"
                        size="0.03"
                        mass="0.5"
                    />

                    <body name="tool" pos="0.5 0 0">

                        <geom
                            type="sphere"
                            size="0.02"
                            mass="0.01"
                        />

                    </body>

                </body>

            </body>

        </body>

    </worldbody>

</mujoco>
"""


@pytest.fixture
def robot_model():

    model = mujoco.MjModel.from_xml_string(
        PLANAR_ROBOT_XML
    )

    data = mujoco.MjData(model)

    mujoco.mj_forward(
        model,
        data,
    )

    metadata = extract_model_metadata(
        model,
        "planar_robot",
    )

    return model, data, metadata


@pytest.fixture
def context(robot_model):

    model, data, metadata = robot_model

    return MuJoCoKinematicsContext(
        model,
        data,
        metadata,
    )


def analytical_fk(q1, q2):

    return np.array([
        np.cos(q1)
        + 0.5 * np.cos(q1 + q2),

        np.sin(q1)
        + 0.5 * np.sin(q1 + q2),

        0.0,
    ])


@pytest.mark.parametrize(
    "q1,q2",
    [
        (0.0, 0.0),
        (np.pi / 2, 0.0),
        (0.0, np.pi / 2),
        (np.pi / 2, -np.pi / 2),
        (0.5, -0.3),
        (-1.0, 1.2),
    ],
)
def test_analytical_forward_kinematics(
    context,
    q1,
    q2,
):

    result = context.forward(
        "tool",
        {
            "joint1": q1,
            "joint2": q2,
        },
    )

    np.testing.assert_allclose(
        result.pose.position,
        analytical_fk(q1, q2),
        atol=1e-9,
    )


def test_random_configurations(context):

    rng = np.random.default_rng(42)

    for _ in range(100):

        q1, q2 = rng.uniform(
            -np.pi,
            np.pi,
            size=2,
        )

        result = context.forward(
            "tool",
            {
                "joint1": q1,
                "joint2": q2,
            },
        )

        np.testing.assert_allclose(
            result.pose.position,
            analytical_fk(q1, q2),
            atol=1e-9,
        )


def test_forward_does_not_modify_live_state(
    robot_model,
):

    model, data, metadata = robot_model

    data.qpos[:] = [0.2, -0.4]

    data.qvel[:] = [0.1, 0.3]

    data.time = 2.0

    mujoco.mj_forward(
        model,
        data,
    )

    original_qpos = data.qpos.copy()

    original_qvel = data.qvel.copy()

    original_xpos = data.xpos.copy()

    original_qacc = data.qacc.copy()

    original_time = data.time

    context = MuJoCoKinematicsContext(
        model,
        data,
        metadata,
    )

    context.forward(
        "tool",
        {
            "joint1": 1.0,
            "joint2": 1.0,
        },
    )

    np.testing.assert_array_equal(
        data.qpos,
        original_qpos,
    )

    np.testing.assert_array_equal(
        data.qvel,
        original_qvel,
    )

    np.testing.assert_array_equal(
        data.xpos,
        original_xpos,
    )

    np.testing.assert_array_equal(
        data.qacc,
        original_qacc,
    )

    assert data.time == original_time


def test_snapshot_independence(robot_model):

    model, data, metadata = robot_model

    data.qpos[:] = [0.2, 0.3]

    context = MuJoCoKinematicsContext(
        model,
        data,
        metadata,
    )

    data.qpos[:] = [1.0, 1.0]

    result = context.forward("tool")

    np.testing.assert_allclose(
        result.pose.position,
        analytical_fk(0.2, 0.3),
        atol=1e-9,
    )


def test_evaluations_are_independent(context):

    context.forward(
        "tool",
        {"joint1": 1.0},
    )

    result = context.forward(
        "tool",
        {"joint2": 0.5},
    )

    np.testing.assert_allclose(
        result.pose.position,
        analytical_fk(0.0, 0.5),
        atol=1e-9,
    )


def test_captured_joint_positions(context):

    assert context.get_joint_positions() == {
        "joint1": 0.0,
        "joint2": 0.0,
    }


def test_reference_body(context):

    result = context.forward(
        "tool",
        {
            "joint1": 0.8,
            "joint2": 0.4,
        },
        reference_body="link2",
    )

    np.testing.assert_allclose(
        result.pose.position,
        [0.5, 0.0, 0.0],
        atol=1e-9,
    )


def test_self_reference(context):

    result = context.forward(
        "tool",
        {
            "joint1": 0.8,
            "joint2": 0.4,
        },
        reference_body="tool",
    )

    np.testing.assert_allclose(
        pose_to_matrix(result.pose),
        np.eye(4),
        atol=1e-9,
    )


def test_tool_offset(context):

    result = context.forward(
        "tool",
        {
            "joint1": np.pi / 2,
            "joint2": 0.0,
        },
        tool=Pose(
            position=(0.2, 0, 0),
        ),
    )

    np.testing.assert_allclose(
        result.pose.position,
        [0, 1.7, 0],
        atol=1e-9,
    )


def test_forward_all(context):

    result = context.forward_all(
        {
            "joint1": 0.5,
            "joint2": -0.3,
        },
    )

    assert set(result) == set(
        context.body_names
    )

    np.testing.assert_allclose(
        result["tool"].position,
        analytical_fk(0.5, -0.3),
        atol=1e-9,
    )


def test_forward_all_relative(context):

    result = context.forward_all(
        reference_body="link2",
    )

    np.testing.assert_allclose(
        pose_to_matrix(result["link2"]),
        np.eye(4),
        atol=1e-9,
    )


def test_unknown_body(context):

    with pytest.raises(
        UnknownFrameError
    ):

        context.forward(
            "nonexistent_body"
        )


def test_unknown_reference_body(context):

    with pytest.raises(
        UnknownFrameError
    ):

        context.forward(
            "tool",
            reference_body="nonexistent_body",
        )


def test_unknown_joint(context):

    with pytest.raises(
        InvalidConfigurationError
    ):

        context.forward(
            "tool",
            {"nonexistent_joint": 0.0},
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.nan,
        np.inf,
        "0.5",
        [0.5],
        100.0,
        -100.0,
    ],
)
def test_invalid_joint_configuration(
    context,
    value,
):

    with pytest.raises(
        InvalidConfigurationError
    ):

        context.forward(
            "tool",
            {"joint1": value},
        )


def test_optional_limit_enforcement(context):

    result = context.forward(
        "tool",
        {"joint1": 4.0},
        enforce_limits=False,
    )

    np.testing.assert_allclose(
        result.pose.position,
        analytical_fk(4.0, 0.0),
        atol=1e-9,
    )


def test_failed_evaluation_does_not_contaminate_context(
    context,
):

    with pytest.raises(
        InvalidConfigurationError
    ):

        context.forward(
            "tool",
            {
                "joint1": 1.0,
                "joint2": 100.0,
            },
        )

    result = context.forward("tool")

    np.testing.assert_allclose(
        result.pose.position,
        analytical_fk(0.0, 0.0),
        atol=1e-9,
    )


def test_concurrent_context_evaluations(context):

    configurations = [
        (0.1 * index, -0.05 * index)
        for index in range(20)
    ]

    def evaluate(configuration):

        q1, q2 = configuration

        result = context.forward(
            "tool",
            {
                "joint1": q1,
                "joint2": q2,
            },
        )

        return result.pose.position

    with ThreadPoolExecutor(
        max_workers=4,
    ) as executor:

        results = list(
            executor.map(
                evaluate,
                configurations,
            )
        )

    for configuration, result in zip(
        configurations,
        results,
    ):

        np.testing.assert_allclose(
            result,
            analytical_fk(*configuration),
            atol=1e-9,
        )
