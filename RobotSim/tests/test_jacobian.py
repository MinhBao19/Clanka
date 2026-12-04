import mujoco
import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from robotsim.physics.mujoco_metadata import (
    extract_model_metadata,
)

from robotsim.kinematics import (
    Pose,
    InvalidConfigurationError,
    UnknownFrameError,
    KinematicsValidationError,
)

from robotsim.kinematics.mujoco_backend import (
    MuJoCoKinematicsContext,
)


ROBOT_XML = """
<mujoco model="jacobian_test_robot">

    <compiler angle="radian"/>

    <option gravity="0 0 0"/>

    <worldbody>

        <body name="base">

            <body name="link1">

                <joint
                    name="joint1"
                    type="hinge"
                    axis="0 0 1"
                    range="-3.14 3.14"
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
                        range="-3.14 3.14"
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
        ROBOT_XML
    )

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    metadata = extract_model_metadata(
        model,
        "jacobian_test_robot",
    )

    return model, data, metadata


@pytest.fixture
def context(robot_model):

    return MuJoCoKinematicsContext(
        *robot_model
    )


def analytical_jacobian(q1, q2):

    return np.array([
        [
            -np.sin(q1)
            - 0.5 * np.sin(q1 + q2),

            -0.5 * np.sin(q1 + q2),
        ],
        [
            np.cos(q1)
            + 0.5 * np.cos(q1 + q2),

            0.5 * np.cos(q1 + q2),
        ],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
    ])


def numerical_jacobian(
    context,
    configuration,
    *,
    body="tool",
    reference_body=None,
    tool=None,
    joint_names=None,
    epsilon=1e-6,
):

    if joint_names is None:

        joint_names = tuple(
            configuration
        )

    result = np.zeros(
        (6, len(joint_names))
    )

    for index, name in enumerate(
        joint_names
    ):

        positive = dict(configuration)

        negative = dict(configuration)

        positive[name] += epsilon

        negative[name] -= epsilon

        pose_positive = context.forward(
            body,
            positive,
            reference_body=reference_body,
            tool=tool,
        ).pose

        pose_negative = context.forward(
            body,
            negative,
            reference_body=reference_body,
            tool=tool,
        ).pose

        result[:3, index] = (
            np.asarray(
                pose_positive.position
            )
            - np.asarray(
                pose_negative.position
            )
        ) / (2.0 * epsilon)

        rotation_positive = (
            Rotation.from_quat(
                pose_positive.orientation
            )
        )

        rotation_negative = (
            Rotation.from_quat(
                pose_negative.orientation
            )
        )

        result[3:, index] = (
            rotation_positive
            * rotation_negative.inv()
        ).as_rotvec() / (2.0 * epsilon)

    return result


@pytest.mark.parametrize(
    "q1,q2",
    [
        (0.0, 0.0),
        (0.5, 0.3),
        (0.5, -0.3),
        (-1.0, 1.2),
        (1.0, -1.0),
    ],
)
def test_analytical_jacobian(
    context,
    q1,
    q2,
):

    result = context.jacobian(
        "tool",
        {
            "joint1": q1,
            "joint2": q2,
        },
    )

    np.testing.assert_allclose(
        result.matrix,
        analytical_jacobian(q1, q2),
        atol=1e-9,
        rtol=0.0,
    )


def test_random_jacobians(context):

    rng = np.random.default_rng(42)

    for _ in range(100):

        q1, q2 = rng.uniform(
            -3.0,
            3.0,
            size=2,
        )

        result = context.jacobian(
            "tool",
            {
                "joint1": q1,
                "joint2": q2,
            },
        )

        np.testing.assert_allclose(
            result.matrix,
            analytical_jacobian(q1, q2),
            atol=1e-9,
            rtol=0.0,
        )


@pytest.mark.parametrize(
    "reference_body",
    [
        None,
        "base",
        "link1",
        "link2",
        "tool",
    ],
)
@pytest.mark.parametrize(
    "tool",
    [
        None,
        Pose(
            position=(0.2, 0.1, 0.05),
        ),
        Pose(
            position=(0.1, -0.2, 0.1),
            orientation=(0.1, 0.2, 0.3, 0.9),
        ),
    ],
)
def test_finite_difference_validation(
    context,
    reference_body,
    tool,
):

    configuration = {
        "joint1": 0.7,
        "joint2": -0.4,
    }

    analytical = context.jacobian(
        "tool",
        configuration,
        reference_body=reference_body,
        tool=tool,
    ).matrix

    numerical = numerical_jacobian(
        context,
        configuration,
        reference_body=reference_body,
        tool=tool,
    )

    np.testing.assert_allclose(
        analytical,
        numerical,
        atol=1e-7,
        rtol=1e-6,
    )


def test_selected_joints(context):

    result = context.jacobian(
        "tool",
        joint_names=["joint2"],
    )

    assert result.shape == (6, 1)

    assert result.joint_names == (
        "joint2",
    )

    np.testing.assert_allclose(
        result.matrix,
        analytical_jacobian(0, 0)[:, [1]],
        atol=1e-9,
    )


def test_joint_ordering(context):

    result = context.jacobian(
        "tool",
        joint_names=[
            "joint2",
            "joint1",
        ],
    )

    np.testing.assert_allclose(
        result.matrix,
        analytical_jacobian(0, 0)[:, [1, 0]],
        atol=1e-9,
    )


def test_column_metadata(context):

    result = context.jacobian("tool")

    assert len(result.columns) == 2

    assert result.columns[0].joint_name == (
        "joint1"
    )

    assert result.columns[1].joint_name == (
        "joint2"
    )

    assert result.columns[0].global_dof_index == 0

    assert result.columns[1].global_dof_index == 1


def test_self_reference(context):

    result = context.jacobian(
        "tool",
        reference_body="tool",
        tool=Pose(
            position=(0.2, 0.1, 0.3),
        ),
    )

    np.testing.assert_allclose(
        result.matrix,
        np.zeros((6, 2)),
        atol=1e-9,
    )


def test_moving_reference(context):

    result = context.jacobian(
        "tool",
        {
            "joint1": 0.7,
            "joint2": -0.4,
        },
        reference_body="link1",
    )

    # Rotation of link1 cannot change
    # the tool pose relative to link1.
    np.testing.assert_allclose(
        result.matrix[:, 0],
        np.zeros(6),
        atol=1e-9,
    )


def test_non_ancestor_joint(context):

    result = context.jacobian(
        "link1",
        joint_names=["joint2"],
    )

    np.testing.assert_allclose(
        result.matrix,
        np.zeros((6, 1)),
        atol=1e-9,
    )


def test_velocity_mapping(context):

    result = context.jacobian("tool")

    velocity = np.array([
        0.2,
        -0.1,
    ])

    expected = (
        analytical_jacobian(0, 0)
        @ velocity
    )

    np.testing.assert_allclose(
        result.cartesian_velocity(
            velocity
        ),
        expected,
    )


def test_wrench_mapping(context):

    result = context.jacobian("tool")

    wrench = np.array([
        1.0,
        2.0,
        3.0,
        0.1,
        0.2,
        0.3,
    ])

    expected = (
        analytical_jacobian(0, 0).T
        @ wrench
    )

    np.testing.assert_allclose(
        result.joint_effort(wrench),
        expected,
    )


def test_virtual_power_consistency(context):

    result = context.jacobian(
        "tool",
        {
            "joint1": 0.5,
            "joint2": 0.3,
        },
    )

    qdot = np.array([0.4, -0.2])

    wrench = np.array([
        2.0,
        -1.0,
        3.0,
        0.5,
        0.2,
        -0.3,
    ])

    cartesian_power = (
        wrench
        @ result.cartesian_velocity(qdot)
    )

    joint_power = (
        result.joint_effort(wrench)
        @ qdot
    )

    assert np.isclose(
        cartesian_power,
        joint_power,
    )


def test_singular_linear_jacobian(context):

    result = context.jacobian(
        "tool",
        {
            "joint1": 0.0,
            "joint2": 0.0,
        },
    )

    diagnostics = result.diagnostics(
        "linear"
    )

    assert diagnostics.rank == 1

    assert diagnostics.rank_deficient

    assert not diagnostics.full_row_rank

    assert np.isinf(
        diagnostics.condition_number
    )


def test_non_singular_planar_jacobian(context):

    result = context.jacobian(
        "tool",
        {
            "joint1": 0.0,
            "joint2": np.pi / 2,
        },
    )

    diagnostics = result.diagnostics(
        "linear"
    )

    assert diagnostics.rank == 2

    assert not diagnostics.rank_deficient

    # A two-DOF planar robot still cannot
    # produce arbitrary 3D linear motion.
    assert not diagnostics.full_row_rank

    assert np.isfinite(
        diagnostics.condition_number
    )


def test_result_is_immutable(context):

    result = context.jacobian("tool")

    with pytest.raises(ValueError):

        result.linear[0, 0] = 100.0

    with pytest.raises(ValueError):

        result.angular.setflags(
            write=True
        )


def test_unknown_body(context):

    with pytest.raises(
        UnknownFrameError
    ):

        context.jacobian(
            "missing_body"
        )


def test_unknown_reference(context):

    with pytest.raises(
        UnknownFrameError
    ):

        context.jacobian(
            "tool",
            reference_body="missing_body",
        )


@pytest.mark.parametrize(
    "joint_names",
    [
        [],
        ["missing_joint"],
        ["joint1", "joint1"],
        "joint1",
        [123],
    ],
)
def test_invalid_joint_selection(
    context,
    joint_names,
):

    with pytest.raises(
        InvalidConfigurationError
    ):

        context.jacobian(
            "tool",
            joint_names=joint_names,
        )


def test_invalid_configuration(context):

    with pytest.raises(
        InvalidConfigurationError
    ):

        context.jacobian(
            "tool",
            {"joint1": 100.0},
        )


def test_invalid_diagnostics_component(context):

    result = context.jacobian("tool")

    with pytest.raises(
        KinematicsValidationError
    ):

        result.diagnostics(
            "invalid"
        )


def test_invalid_velocity(context):

    result = context.jacobian("tool")

    with pytest.raises(
        KinematicsValidationError
    ):

        result.cartesian_velocity(
            [1.0, 2.0, 3.0]
        )


def test_invalid_wrench(context):

    result = context.jacobian("tool")

    with pytest.raises(
        KinematicsValidationError
    ):

        result.joint_effort(
            [1.0, 2.0, 3.0]
        )


def test_live_state_isolation(robot_model):

    model, data, metadata = robot_model

    data.qpos[:] = [0.2, 0.3]

    data.qvel[:] = [0.1, -0.1]

    mujoco.mj_forward(model, data)

    before_qpos = data.qpos.copy()

    before_qvel = data.qvel.copy()

    before_xpos = data.xpos.copy()

    before_time = data.time

    context = MuJoCoKinematicsContext(
        model,
        data,
        metadata,
    )

    context.jacobian(
        "tool",
        {
            "joint1": 1.0,
            "joint2": -1.0,
        },
    )

    np.testing.assert_array_equal(
        data.qpos,
        before_qpos,
    )

    np.testing.assert_array_equal(
        data.qvel,
        before_qvel,
    )

    np.testing.assert_array_equal(
        data.xpos,
        before_xpos,
    )

    assert data.time == before_time


def test_independent_evaluations(context):

    context.jacobian(
        "tool",
        {"joint1": 1.0},
    )

    result = context.jacobian(
        "tool",
        {"joint2": 0.5},
    )

    np.testing.assert_allclose(
        result.matrix,
        analytical_jacobian(0.0, 0.5),
        atol=1e-9,
    )

@pytest.mark.parametrize(
    "joint_type,expected_dofs",
    [
        ("hinge", 1),
        ("slide", 1),
        ("ball", 3),
        ("free", 6),
    ],
)
def test_joint_dof_support(
    joint_type,
    expected_dofs,
):

    xml = f"""
    <mujoco model="joint_test">

        <worldbody>

            <body name="moving">

                <joint
                    name="joint"
                    type="{joint_type}"
                />

                <geom
                    type="sphere"
                    size="0.1"
                    mass="1"
                />

                <body name="tool" pos="0.5 0 0">

                    <geom
                        type="sphere"
                        size="0.05"
                        mass="0.1"
                    />

                </body>

            </body>

        </worldbody>

    </mujoco>
    """

    model = mujoco.MjModel.from_xml_string(
        xml
    )

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    metadata = extract_model_metadata(
        model,
        "joint_test",
    )

    context = MuJoCoKinematicsContext(
        model,
        data,
        metadata,
    )

    result = context.jacobian(
        "tool",
        joint_names=["joint"],
    )

    assert result.shape == (
        6,
        expected_dofs,
    )

    assert result.dof_count == expected_dofs

    assert tuple(
        column.local_dof_index
        for column in result.columns
    ) == tuple(
        range(expected_dofs)
    )

    # Validate against numerical integration
    # in velocity-coordinate space rather than
    # directly perturbing quaternion components.

    epsilon = 1e-6

    numerical = np.zeros(
        (6, expected_dofs)
    )

    body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "tool",
    )

    for index in range(expected_dofs):

        velocity = np.zeros(model.nv)

        velocity[index] = 1.0

        qpos_positive = data.qpos.copy()

        qpos_negative = data.qpos.copy()

        mujoco.mj_integratePos(
            model,
            qpos_positive,
            velocity,
            epsilon,
        )

        mujoco.mj_integratePos(
            model,
            qpos_negative,
            velocity,
            -epsilon,
        )

        positive = mujoco.MjData(model)

        negative = mujoco.MjData(model)

        positive.qpos[:] = qpos_positive

        negative.qpos[:] = qpos_negative

        mujoco.mj_kinematics(
            model,
            positive,
        )

        mujoco.mj_kinematics(
            model,
            negative,
        )

        numerical[:3, index] = (
            positive.xpos[body_id]
            - negative.xpos[body_id]
        ) / (2.0 * epsilon)

        positive_rotation = (
            Rotation.from_quat(
                positive.xquat[
                    body_id,
                    [1, 2, 3, 0],
                ]
            )
        )

        negative_rotation = (
            Rotation.from_quat(
                negative.xquat[
                    body_id,
                    [1, 2, 3, 0],
                ]
            )
        )

        numerical[3:, index] = (
            positive_rotation
            * negative_rotation.inv()
        ).as_rotvec() / (2.0 * epsilon)

    np.testing.assert_allclose(
        result.matrix,
        numerical,
        atol=1e-7,
        rtol=1e-6,
    )