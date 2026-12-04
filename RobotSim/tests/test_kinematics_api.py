from pathlib import Path

import numpy as np
import pytest

from fastapi.testclient import TestClient

from robotsim.api import create_app

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine

from robotsim.kinematics import Pose


ROOT = Path(__file__).resolve().parents[1]

PREFIX = "/api/v1"

PANDA = (
    f"{PREFIX}/robots/panda_1/kinematics"
)

PANDA_2 = (
    f"{PREFIX}/robots/panda_2/kinematics"
)

UR5E = (
    f"{PREFIX}/robots/ur5e_1/kinematics"
)


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture(scope="module")
def engine():

    config = ConfigLoader(ROOT).load(

        ROOT / "configs/multi_robot.yaml"
    )

    config.simulation.mode = "fixed_step"

    config.simulation.max_steps = None

    with SimulationEngine(config) as engine:

        yield engine


@pytest.fixture
def client(engine):

    engine.reset()

    with TestClient(
        create_app(engine)
    ) as client:

        yield client


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def assert_pose_close(
    actual,
    expected,
    atol=1e-8,
):

    np.testing.assert_allclose(

        actual["position"],

        expected.position,

        atol=atol,
    )

    actual_quaternion = np.asarray(
        actual["orientation"]
    )

    expected_quaternion = np.asarray(
        expected.orientation
    )

    # q and -q represent the same orientation.

    assert abs(

        np.dot(
            actual_quaternion,
            expected_quaternion,
        )

    ) == pytest.approx(
        1.0,
        abs=atol,
    )


def create_target(
    client,
    endpoint=PANDA,
    body="hand",
    reference_body="link0",
    joint_positions=None,
):

    if joint_positions is None:

        joint_positions = {

            "joint1": 0.25,

            "joint2": 0.15,
        }

    response = client.post(

        f"{endpoint}/fk",

        json={

            "body": body,

            "reference_body": reference_body,

            "joint_positions": joint_positions,
        },
    )

    assert response.status_code == 200

    return response.json()["pose"]


# ---------------------------------------------------------
# Capabilities
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "endpoint",
    [
        PANDA,
        PANDA_2,
        UR5E,
    ],
)
def test_capabilities(
    client,
    endpoint,
):

    response = client.get(endpoint)

    assert response.status_code == 200

    payload = response.json()

    assert payload["body_names"]

    assert payload["joint_names"]

    assert payload["default_ik_joint_names"]

    assert payload["modifies_simulation"] is False

    assert (
        payload["inverse_kinematics"]
        ["collision_aware"]
        is False
    )

    assert (
        payload["coordinate_system"]
        ["quaternion_order"]
        == "xyzw"
    )


def test_global_capabilities(client):

    response = client.get(
        f"{PREFIX}/capabilities"
    )

    assert response.status_code == 200

    assert (
        response.json()["kinematics"]
        ["inverse_kinematics"]
        is True
    )


def test_openapi(client):

    response = client.get(
        "/openapi.json"
    )

    assert response.status_code == 200

    paths = response.json()["paths"]

    base = (
        f"{PREFIX}/robots/"
        "{name}/kinematics"
    )

    assert base in paths

    assert f"{base}/fk" in paths

    assert f"{base}/fk/all" in paths

    assert f"{base}/jacobian" in paths

    assert f"{base}/ik" in paths


# ---------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------

def test_current_fk(
    client,
    engine,
):

    response = client.post(

        f"{PANDA}/fk",

        json={
            "body": "hand",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    expected = (

        engine.get_robot("panda_1")

        .forward_kinematics("hand")
    )

    assert_pose_close(
        payload["pose"],
        expected.pose,
    )

    assert_pose_close(
        payload["world_pose"],
        expected.world_pose,
    )


def test_hypothetical_fk(
    client,
    engine,
):

    positions = {

        "joint1": 0.4,

        "joint2": -0.3,
    }

    response = client.post(

        f"{PANDA}/fk",

        json={

            "body": "hand",

            "joint_positions": positions,
        },
    )

    assert response.status_code == 200

    expected = (

        engine.get_robot("panda_1")

        .forward_kinematics(
            "hand",
            positions,
        )
    )

    assert_pose_close(

        response.json()["pose"],

        expected.pose,
    )


def test_reference_frame(
    client,
    engine,
):

    response = client.post(

        f"{PANDA}/fk",

        json={

            "body": "hand",

            "reference_body": "link0",
        },
    )

    assert response.status_code == 200

    expected = (

        engine.get_robot("panda_1")

        .forward_kinematics(

            "hand",

            reference_body="link0",
        )
    )

    assert_pose_close(

        response.json()["pose"],

        expected.pose,
    )


def test_tool_offset(
    client,
    engine,
):

    response = client.post(

        f"{PANDA}/fk",

        json={

            "body": "hand",

            "tool": {

                "position": [
                    0.0,
                    0.0,
                    0.15,
                ],

                "orientation": [
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
            },
        },
    )

    assert response.status_code == 200

    expected = (

        engine.get_robot("panda_1")

        .forward_kinematics(

            "hand",

            tool=Pose(
                position=(0.0, 0.0, 0.15),
            ),
        )
    )

    assert_pose_close(

        response.json()["pose"],

        expected.pose,
    )


def test_forward_all(
    client,
    engine,
):

    response = client.post(

        f"{PANDA}/fk/all",

        json={

            "reference_body": "link0",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    expected = (

        engine.get_robot("panda_1")

        .create_kinematics_context()

        .forward_all(
            reference_body="link0",
        )
    )

    assert set(
        payload["poses"]
    ) == set(expected)

    for name, pose in expected.items():

        assert_pose_close(

            payload["poses"][name],

            pose,
        )


def test_multi_robot_reference_isolation(
    client,
):

    request = {

        "body": "hand",

        "reference_body": "link0",

        "joint_positions": {

            "joint1": 0.2,

            "joint2": 0.3,
        },
    }

    first = client.post(
        f"{PANDA}/fk",
        json=request,
    )

    second = client.post(
        f"{PANDA_2}/fk",
        json=request,
    )

    assert first.status_code == 200

    assert second.status_code == 200

    first = first.json()

    second = second.json()

    np.testing.assert_allclose(

        first["pose"]["position"],

        second["pose"]["position"],

        atol=1e-8,
    )

    assert not np.allclose(

        first["world_pose"]["position"],

        second["world_pose"]["position"],
    )


# ---------------------------------------------------------
# Jacobian
# ---------------------------------------------------------

def test_jacobian(
    client,
    engine,
):

    names = [

        f"joint{i}"

        for i in range(1, 8)
    ]

    response = client.post(

        f"{PANDA}/jacobian",

        json={

            "body": "hand",

            "reference_body": "link0",

            "joint_names": names,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    expected = (

        engine.get_robot("panda_1")

        .jacobian(

            "hand",

            reference_body="link0",

            joint_names=names,
        )
    )

    matrix = np.asarray(
        payload["matrix"]
    )

    assert matrix.shape == (6, 7)

    np.testing.assert_allclose(

        matrix,

        np.asarray(expected.matrix),

        atol=1e-10,
    )


def test_jacobian_selected_joints(
    client,
):

    response = client.post(

        f"{PANDA}/jacobian",

        json={

            "body": "hand",

            "joint_names": [

                "joint1",

                "joint3",
            ],
        },
    )

    assert response.status_code == 200

    matrix = np.asarray(
        response.json()["matrix"]
    )

    assert matrix.shape == (6, 2)


def test_singular_jacobian_serialization(
    client,
):

    response = client.post(

        f"{PANDA}/jacobian",

        json={

            "body": "hand",

            "reference_body": "hand",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    matrix = np.asarray(
        payload["matrix"]
    )

    np.testing.assert_allclose(

        matrix,

        0.0,

        atol=1e-10,
    )

    assert "Infinity" not in response.text

    assert "NaN" not in response.text


# ---------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "mode",
    [
        "position",
        "orientation",
        "pose",
    ],
)
def test_inverse_kinematics(
    client,
    mode,
):

    target = create_target(client)

    response = client.post(

        f"{PANDA}/ik",

        json={

            "body": "hand",

            "reference_body": "link0",

            "target": target,

            "options": {

                "mode": mode,

                "max_iterations": 150,
            },
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "converged"

    assert payload["success"] is True


def test_ur5e_inverse_kinematics(
    client,
):

    target = create_target(

        client,

        endpoint=UR5E,

        body="wrist_3_link",

        reference_body="base",

        joint_positions={

            "shoulder_pan_joint": -1.3,

            "elbow_joint": 1.4,
        },
    )

    response = client.post(

        f"{UR5E}/ik",

        json={

            "body": "wrist_3_link",

            "reference_body": "base",

            "target": target,

            "options": {

                "mode": "pose",
            },
        },
    )

    assert response.status_code == 200

    assert (
        response.json()["status"]
        == "converged"
    )


def test_unreachable_target(
    client,
):

    response = client.post(

        f"{PANDA}/ik",

        json={

            "body": "hand",

            "reference_body": "link0",

            "target": {

                "position": [
                    100.0,
                    100.0,
                    100.0,
                ],
            },

            "options": {

                "mode": "position",

                "max_iterations": 20,
            },
        },
    )

    # A valid but unsuccessful optimization problem
    # must not produce an HTTP error.

    assert response.status_code == 200

    assert (
        response.json()["success"]
        is False
    )


# ---------------------------------------------------------
# Live simulation isolation
# ---------------------------------------------------------

def test_live_state_unchanged(
    client,
    engine,
):

    before = engine.get_state()

    target = create_target(client)

    requests = [

        (
            f"{PANDA}/fk",

            {

                "body": "hand",

                "joint_positions": {
                    "joint1": 0.5,
                },
            },
        ),

        (
            f"{PANDA}/fk/all",

            {},
        ),

        (
            f"{PANDA}/jacobian",

            {
                "body": "hand",
            },
        ),

        (
            f"{PANDA}/ik",

            {

                "body": "hand",

                "reference_body": "link0",

                "target": target,
            },
        ),
    ]

    for endpoint, payload in requests:

        response = client.post(

            endpoint,

            json=payload,
        )

        assert response.status_code == 200

    after = engine.get_state()

    assert before.time == after.time

    for attribute in (

        "qpos",

        "qvel",

        "qacc",

        "ctrl",

        "body_positions",

        "body_orientations",
    ):

        np.testing.assert_array_equal(

            getattr(before, attribute),

            getattr(after, attribute),
        )


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "suffix,payload",
    [
        (
            "/fk",
            {"body": "unknown_body"},
        ),
        (
            "/fk",
            {
                "body": "hand",
                "reference_body": "unknown",
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "joint_positions": {
                    "unknown_joint": 0.0,
                },
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "joint_positions": {
                    "joint1": 100.0,
                },
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "joint_positions": {
                    "joint1": True,
                },
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "joint_positions": {
                    "joint1": "0.2",
                },
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "tool": {
                    "orientation": [0, 0, 0, 0],
                },
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "tool": {
                    "position": [0, 0],
                },
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "unexpected": True,
            },
        ),
        (
            "/fk",
            {
                "body": "hand",
                "enforce_limits": "false",
            },
        ),
        (
            "/jacobian",
            {
                "body": "hand",
                "joint_names": [],
            },
        ),
        (
            "/jacobian",
            {
                "body": "hand",
                "joint_names": [
                    "joint1",
                    "joint1",
                ],
            },
        ),
        (
            "/ik",
            {
                "body": "hand",
                "target": {},
                "options": {
                    "mode": "unknown",
                },
            },
        ),
        (
            "/ik",
            {
                "body": "hand",
                "target": {},
                "options": {
                    "max_iterations": 1001,
                },
            },
        ),
        (
            "/ik",
            {
                "body": "hand",
                "target": {},
                "options": {
                    "max_iterations": True,
                },
            },
        ),
        (
            "/ik",
            {
                "body": "hand",
                "target": {},
                "options": {
                    "damping": -0.1,
                },
            },
        ),
        (
            "/ik",
            {
                "body": "hand",
                "target": {},
                "initial_positions": {
                    "joint1": True,
                },
            },
        ),
    ],
)
def test_invalid_requests(
    client,
    suffix,
    payload,
):

    response = client.post(

        f"{PANDA}{suffix}",

        json=payload,
    )

    assert response.status_code == 422


def test_unknown_robot(client):

    response = client.get(

        f"{PREFIX}/robots/"
        "unknown/kinematics"
    )

    assert response.status_code == 404


def test_optional_limit_enforcement(client):

    response = client.post(

        f"{PANDA}/fk",

        json={

            "body": "hand",

            "joint_positions": {

                "joint1": 10.0,
            },

            "enforce_limits": False,
        },
    )

    assert response.status_code == 200

def test_jacobian_diagnostics(client):

    response = client.post(
        f"{PANDA}/jacobian",
        json={
            "body": "hand",
            "joint_names": [
                f"joint{i}"
                for i in range(1, 8)
            ],
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["dof_count"] == 7

    assert len(payload["joint_names"]) == 7

    assert set(payload["diagnostics"]) == {
        "full",
        "linear",
        "angular",
    }

    full = payload["diagnostics"]["full"]

    assert full["rows"] == 6

    assert full["columns"] == 7

    assert full["rank"] <= 6

    assert len(full["singular_values"]) == 6


def test_singular_jacobian_diagnostics(client):

    response = client.post(
        f"{PANDA}/jacobian",
        json={
            "body": "hand",
            "reference_body": "hand",
        },
    )

    assert response.status_code == 200

    diagnostics = (
        response.json()["diagnostics"]["full"]
    )

    assert diagnostics["rank_deficient"] is True

    assert diagnostics["full_row_rank"] is False

    assert diagnostics["condition_number"] is None


def test_extended_ik_options(client):

    target = create_target(client)

    response = client.post(
        f"{PANDA}/ik",
        json={
            "body": "hand",
            "reference_body": "link0",
            "target": target,
            "options": {
                "mode": "pose",
                "max_iterations": 150,
                "position_tolerance": 1e-4,
                "orientation_tolerance": 1e-3,
                "position_weight": 1.0,
                "orientation_weight": 0.5,
                "damping": 0.01,
                "max_joint_step": 0.2,
                "minimum_step": 1e-9,
                "max_backtracking_steps": 12,
            },
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["success"] is True

    assert payload["elapsed_ms"] >= 0.0

    assert payload["elapsed_ms"] == pytest.approx(
        payload["elapsed_seconds"] * 1000.0
    )


def test_excessive_backtracking_budget(client):

    response = client.post(
        f"{PANDA}/ik",
        json={
            "body": "hand",
            "target": {},
            "options": {
                "max_backtracking_steps": 1000,
            },
        },
    )

    assert response.status_code == 422