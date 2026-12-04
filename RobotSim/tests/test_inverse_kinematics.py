import mujoco
import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from robotsim.physics.mujoco_metadata import (
    extract_model_metadata,
)

from robotsim.kinematics import (
    Pose,
    IKMode,
    IKStatus,
    IKOptions,
    DampedLeastSquaresSolver,
    InvalidConfigurationError,
    KinematicsValidationError,
    UnknownFrameError,
)

from robotsim.kinematics.mujoco_backend import (
    MuJoCoKinematicsContext,
)


ROBOT_XML = """
<mujoco model="ik_test_robot">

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

    data.qpos[:] = [
        0.2,
        0.4,
    ]

    mujoco.mj_forward(
        model,
        data,
    )

    metadata = extract_model_metadata(
        model,
        "ik_test_robot",
    )

    return model, data, metadata


@pytest.fixture
def context(robot_model):

    return MuJoCoKinematicsContext(
        *robot_model
    )


@pytest.fixture
def solver():

    return DampedLeastSquaresSolver()


def analytical_pose(q1, q2):

    return Pose(
        position=(
            np.cos(q1)
            + 0.5 * np.cos(q1 + q2),

            np.sin(q1)
            + 0.5 * np.sin(q1 + q2),

            0.0,
        ),
        orientation=tuple(
            Rotation.from_euler(
                "z",
                q1 + q2,
            ).as_quat()
        ),
    )


@pytest.mark.parametrize(
    "q1,q2",
    [
        (0.4, 0.5),
        (0.7, 0.3),
        (-0.3, 0.8),
        (0.8, -0.4),
        (-0.5, -0.7),
    ],
)
def test_reachable_position(
    context,
    solver,
    q1,
    q2,
):

    target = analytical_pose(
        q1,
        q2,
    )

    result = solver.solve(
        context,
        "tool",
        target,
        options=IKOptions(
            mode=IKMode.POSITION,
        ),
    )

    assert result.success

    assert (
        result.position_error
        <= 1e-4
    )


@pytest.mark.parametrize(
    "q1,q2",
    [
        (0.4, 0.5),
        (0.7, 0.3),
        (-0.3, 0.8),
        (0.8, -0.4),
    ],
)
def test_reachable_pose(
    context,
    solver,
    q1,
    q2,
):

    target = analytical_pose(
        q1,
        q2,
    )

    result = solver.solve(
        context,
        "tool",
        target,
    )

    assert result.success

    assert result.position_error <= 1e-4

    assert result.orientation_error <= 1e-3


def test_orientation_only(
    context,
    solver,
):

    target = Pose(
        position=(100, 100, 100),
        orientation=tuple(
            Rotation.from_euler(
                "z",
                1.2,
            ).as_quat()
        ),
    )

    result = solver.solve(
        context,
        "tool",
        target,
        options=IKOptions(
            mode=IKMode.ORIENTATION,
        ),
    )

    assert result.success

    assert result.orientation_error <= 1e-3

    assert result.position_error > 100.0


def test_position_only_ignores_orientation(
    context,
    solver,
):

    target = Pose(
        position=analytical_pose(
            0.5,
            0.7,
        ).position,
        orientation=tuple(
            Rotation.from_euler(
                "x",
                np.pi,
            ).as_quat()
        ),
    )

    result = solver.solve(
        context,
        "tool",
        target,
        options=IKOptions(
            mode=IKMode.POSITION,
        ),
    )

    assert result.success

    assert result.position_error <= 1e-4

    assert result.orientation_error > 1.0


def test_already_at_target(
    context,
    solver,
):

    target = context.forward(
        "tool"
    ).pose

    result = solver.solve(
        context,
        "tool",
        target,
    )

    assert result.success

    assert result.iterations == 0


def test_unreachable_target(
    context,
    solver,
):

    result = solver.solve(
        context,
        "tool",
        Pose(
            position=(10, 10, 10),
        ),
        options=IKOptions(
            mode=IKMode.POSITION,
        ),
    )

    assert not result.success

    assert result.status in (
        IKStatus.STALLED,
        IKStatus.MAX_ITERATIONS,
    )

    assert np.isfinite(
        result.position_error
    )


def test_selected_joint(
    context,
    solver,
):

    target = context.forward(
        "tool",
        {"joint2": 0.9},
    ).pose

    result = solver.solve(
        context,
        "tool",
        target,
        joint_names=["joint2"],
    )

    assert result.success

    assert set(
        result.joint_positions
    ) == {"joint2"}

    assert np.isclose(
        result.joint_positions["joint2"],
        0.9,
        atol=1e-3,
    )


def test_reference_frame(
    context,
    solver,
):

    target = context.forward(
        "tool",
        {"joint2": 0.8},
        reference_body="link1",
    ).pose

    result = solver.solve(
        context,
        "tool",
        target,
        joint_names=["joint2"],
        reference_body="link1",
    )

    assert result.success

    assert result.position_error <= 1e-4


def test_tool_offset(
    context,
    solver,
):

    tool = Pose(
        position=(0.2, 0.1, 0.0),
    )

    target = context.forward(
        "tool",
        {
            "joint1": 0.6,
            "joint2": 0.7,
        },
        tool=tool,
    ).pose

    result = solver.solve(
        context,
        "tool",
        target,
        tool=tool,
    )

    assert result.success

    assert result.tool == tool


def test_initial_configuration(
    context,
    solver,
):

    target = analytical_pose(
        0.6,
        -0.5,
    )

    result = solver.solve(
        context,
        "tool",
        target,
        initial_positions={
            "joint1": 0.5,
            "joint2": -0.4,
        },
    )

    assert result.success


def test_joint_limits_respected(
    context,
    solver,
):

    result = solver.solve(
        context,
        "tool",
        Pose(
            position=(-10, -10, 0),
        ),
        options=IKOptions(
            mode=IKMode.POSITION,
        ),
    )

    for name, value in (
        result.joint_positions.items()
    ):

        joint = context.get_joint_info(name)

        lower, upper = joint.position_range

        assert lower <= value <= upper


def test_active_joint_bound():

    xml = """
    <mujoco model="bounded_slide">

        <worldbody>

            <body name="moving">

                <joint
                    name="slide"
                    type="slide"
                    axis="1 0 0"
                    range="0 0.2"
                />

                <geom
                    type="sphere"
                    size="0.05"
                    mass="1"
                />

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
        "bounded_slide",
    )

    context = MuJoCoKinematicsContext(
        model,
        data,
        metadata,
    )

    solver = DampedLeastSquaresSolver()

    result = solver.solve(
        context,
        "moving",
        Pose(position=(1.0, 0.0, 0.0)),
        options=IKOptions(
            mode=IKMode.POSITION,
        ),
    )

    assert not result.success

    assert np.isclose(
        result.joint_positions["slide"],
        0.2,
    )

    assert result.status == IKStatus.STALLED


def test_error_history_is_monotonic(
    context,
    solver,
):

    result = solver.solve(
        context,
        "tool",
        analytical_pose(0.7, 0.9),
    )

    errors = np.asarray([
        item.weighted_error
        for item in result.history
    ])

    assert np.all(
        np.diff(errors) <= 1e-12
    )


def test_iteration_limit(
    context,
    solver,
):

    result = solver.solve(
        context,
        "tool",
        analytical_pose(1.5, 1.5),
        options=IKOptions(
            max_iterations=1,
            max_joint_step=0.01,
        ),
    )

    assert not result.success

    assert result.iterations <= 1

    assert result.status == (
        IKStatus.MAX_ITERATIONS
    )


def test_solution_matches_reported_pose(
    context,
    solver,
):

    result = solver.solve(
        context,
        "tool",
        analytical_pose(0.5, 0.7),
    )

    recovered = context.forward(
        "tool",
        result.joint_positions,
    ).pose

    np.testing.assert_allclose(
        recovered.position,
        result.achieved.position,
        atol=1e-9,
    )


def test_live_state_isolation(
    robot_model,
    solver,
):

    model, data, metadata = robot_model

    before_qpos = data.qpos.copy()

    before_qvel = data.qvel.copy()

    before_ctrl = data.ctrl.copy()

    before_xpos = data.xpos.copy()

    before_time = data.time

    context = MuJoCoKinematicsContext(
        model,
        data,
        metadata,
    )

    solver.solve(
        context,
        "tool",
        analytical_pose(0.7, 0.8),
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
        data.ctrl,
        before_ctrl,
    )

    np.testing.assert_array_equal(
        data.xpos,
        before_xpos,
    )

    assert data.time == before_time


@pytest.mark.parametrize(
    "initial_positions",
    [
        {"joint1": 100.0},
        {"joint1": np.nan},
        {"joint1": np.inf},
        {"joint1": True},
        {"joint1": "0.5"},
        {"missing_joint": 0.0},
    ],
)
def test_invalid_initial_configuration(
    context,
    solver,
    initial_positions,
):

    with pytest.raises(
        InvalidConfigurationError
    ):

        solver.solve(
            context,
            "tool",
            Pose.identity(),
            initial_positions=initial_positions,
        )


@pytest.mark.parametrize(
    "joint_names",
    [
        [],
        ["joint1", "joint1"],
        ["missing_joint"],
        "joint1",
    ],
)
def test_invalid_joint_selection(
    context,
    solver,
    joint_names,
):

    with pytest.raises(
        InvalidConfigurationError
    ):

        solver.solve(
            context,
            "tool",
            Pose.identity(),
            joint_names=joint_names,
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {"damping": 0.0},
        {"damping": -1.0},
        {"damping": np.nan},
        {"max_iterations": 0},
        {"max_iterations": True},
        {"position_tolerance": -1.0},
        {"orientation_tolerance": 0.0},
        {"position_weight": 0.0},
        {"max_joint_step": 0.0},
        {"max_backtracking_steps": 0},
        {"mode": "invalid"},
    ],
)
def test_invalid_options(parameters):

    with pytest.raises(
        KinematicsValidationError
    ):

        IKOptions(**parameters)


def test_unknown_body(
    context,
    solver,
):

    with pytest.raises(
        UnknownFrameError
    ):

        solver.solve(
            context,
            "missing_body",
            Pose.identity(),
        )


def test_immutable_result(
    context,
    solver,
):

    result = solver.solve(
        context,
        "tool",
        analytical_pose(0.4, 0.5),
    )

    with pytest.raises(TypeError):

        result.joint_positions["joint1"] = 100.0


def test_dls_near_singularity(
    context,
    solver,
):

    target = analytical_pose(
        0.1,
        0.2,
    )

    result = solver.solve(
        context,
        "tool",
        target,
        initial_positions={
            "joint1": 0.0,
            "joint2": 0.0,
        },
        options=IKOptions(
            mode=IKMode.POSITION,
        ),
    )

    assert result.success

    assert result.position_error <= 1e-4
