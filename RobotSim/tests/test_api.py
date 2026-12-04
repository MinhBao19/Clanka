from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from robotsim.api import create_app

from robotsim.communication import (
    decode_rendering_frame,
)

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine


ROOT = Path(__file__).resolve().parents[1]

PREFIX = "/api/v1"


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


def test_health(client):

    response = client.get(
        f"{PREFIX}/health"
    )

    assert response.status_code == 200

    assert response.json()["status"] == "ok"


def test_capabilities(client):

    response = client.get(
        f"{PREFIX}/capabilities"
    )

    assert response.status_code == 200

    assert response.json()["hardware_control"] is False


def test_openapi(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200


def test_simulation_status(client):

    response = client.get(
        f"{PREFIX}/simulation"
    )

    assert response.status_code == 200

    assert response.json()["mode"] == "fixed_step"


def test_scene(client):

    response = client.get(
        f"{PREFIX}/scene"
    )

    assert response.status_code == 200

    assert len(
        response.json()["robot_names"]
    ) == 3


def test_entities(client):

    response = client.get(
        f"{PREFIX}/scene/entities"
    )

    assert response.status_code == 200

    assert len(response.json()) == 6


def test_entity_lookup(client):

    response = client.get(
        f"{PREFIX}/scene/entities/cube_1"
    )

    assert response.status_code == 200

    assert response.json()["name"] == "cube_1"


def test_entity_pose(client):

    response = client.get(
        f"{PREFIX}/scene/entities/cube_1/pose"
    )

    assert response.status_code == 200

    assert len(
        response.json()["position"]
    ) == 3


def test_unknown_entity(client):

    response = client.get(
        f"{PREFIX}/scene/entities/unknown"
    )

    assert response.status_code == 404


def test_robot_list(client):

    response = client.get(
        f"{PREFIX}/robots"
    )

    assert response.status_code == 200

    assert len(response.json()) == 3


def test_robot_metadata(client):

    response = client.get(
        f"{PREFIX}/robots/panda_1"
    )

    assert response.status_code == 200

    assert response.json()["name"] == "panda_1"


def test_robot_state(client):

    response = client.get(
        f"{PREFIX}/robots/panda_1/state"
    )

    assert response.status_code == 200

    assert response.json()["source"] == "simulation"

    assert "joints" in response.json()["state"]


def test_unknown_robot(client):

    response = client.get(
        f"{PREFIX}/robots/unknown"
    )

    assert response.status_code == 404


def test_step(client):

    response = client.post(

        f"{PREFIX}/simulation/step",

        json={"steps": 100},
    )

    assert response.status_code == 200

    assert (
        response.json()["statistics"]["step_count"]
        == 100
    )


@pytest.mark.parametrize(
    "steps",
    [0, -1, True, 1.5, 10001],
)
def test_invalid_steps(client, steps):

    response = client.post(

        f"{PREFIX}/simulation/step",

        json={"steps": steps},
    )

    assert response.status_code == 422


def test_reset(client):

    client.post(

        f"{PREFIX}/simulation/step",

        json={"steps": 100},
    )

    response = client.post(
        f"{PREFIX}/simulation/reset"
    )

    assert response.status_code == 200

    assert (
        response.json()["statistics"]["step_count"]
        == 0
    )


def test_joint_command(client):

    response = client.post(

        f"{PREFIX}/robots/panda_1/joints",

        json={

            "positions": {

                "joint1": 0.3
            }
        },
    )

    assert response.status_code == 200

    assert response.json()["accepted"]


def test_joint_limit(client):

    response = client.post(

        f"{PREFIX}/robots/panda_1/joints",

        json={

            "positions": {

                "joint1": 100.0
            }
        },
    )

    assert response.status_code == 422


def test_unknown_joint(client):

    response = client.post(

        f"{PREFIX}/robots/panda_1/joints",

        json={

            "positions": {

                "unknown_joint": 0.0
            }
        },
    )

    assert response.status_code in (404, 422)


def test_empty_joint_command(client):

    response = client.post(

        f"{PREFIX}/robots/panda_1/joints",

        json={"positions": {}},
    )

    assert response.status_code == 422


def test_joint_motion(client):

    client.post(

        f"{PREFIX}/robots/panda_1/joints",

        json={

            "positions": {

                "joint1": 0.3
            }
        },
    )

    response = client.post(

        f"{PREFIX}/simulation/step",

        json={"steps": 1000},
    )

    assert response.status_code == 200

    response = client.get(
        f"{PREFIX}/robots/panda_1/state"
    )

    position = (
        response.json()
        ["state"]["joints"]["joint1"]["position"]
    )

    assert position == pytest.approx(
        0.3,
        abs=0.03,
    )


def test_hold(client):

    response = client.post(
        f"{PREFIX}/robots/panda_1/hold"
    )

    assert response.status_code == 200


def test_rendering_metadata(client):

    response = client.get(
        f"{PREFIX}/rendering/metadata"
    )

    assert response.status_code == 200

    assert "geometries" in response.json()

    assert "resolved_materials" in response.json()


def test_asset_manifest(client):

    response = client.get(
        f"{PREFIX}/rendering/manifest"
    )

    assert response.status_code == 200

    assert response.json()["reference_count"] > 0


def test_asset_descriptor(client):

    manifest = client.get(
        f"{PREFIX}/rendering/manifest"
    ).json()

    content_hash = (
        manifest["meshes"][0]["content_hash"]
    )

    response = client.get(

        f"{PREFIX}/rendering/assets/"
        f"{content_hash}"
    )

    assert response.status_code == 200

    assert response.json()["type"] == "mesh"

    assert "vertices" in response.json()["arrays"]


def test_binary_asset(client):

    manifest = client.get(
        f"{PREFIX}/rendering/manifest"
    ).json()

    content_hash = (
        manifest["meshes"][0]["content_hash"]
    )

    descriptor = client.get(

        f"{PREFIX}/rendering/assets/"
        f"{content_hash}"
    ).json()

    response = client.get(

        f"{PREFIX}/rendering/assets/"
        f"{content_hash}/vertices"
    )

    assert response.status_code == 200

    assert len(response.content) == (

        descriptor["arrays"]
        ["vertices"]["byte_count"]
    )


def test_unknown_asset(client):

    response = client.get(

        f"{PREFIX}/rendering/assets/unknown"
    )

    assert response.status_code == 404


def test_json_snapshot(client):

    response = client.get(
        f"{PREFIX}/rendering/snapshot"
    )

    assert response.status_code == 200

    assert len(
        response.json()["body_positions"]
    ) == 31


def test_binary_snapshot(client):

    response = client.get(

        f"{PREFIX}/rendering/snapshot/binary"
    )

    assert response.status_code == 200

    frame = decode_rendering_frame(
        response.content
    )

    assert frame.body_count == 31


def test_rendering_websocket(client):

    with client.websocket_connect(
        "/ws/v1/rendering?rate=60"
    ) as websocket:

        payload = websocket.receive_bytes()

        frame = decode_rendering_frame(payload)

        assert frame.body_count == 31


def test_state_websocket(client):

    with client.websocket_connect(
        "/ws/v1/state?rate=30"
    ) as websocket:

        message = websocket.receive_json()

        assert message["type"] == "robot_states"

        assert len(message["robots"]) == 3


def test_telemetry_websocket(client):

    with client.websocket_connect(
        "/ws/v1/telemetry?rate=10"
    ) as websocket:

        message = websocket.receive_json()

        assert message["type"] == "telemetry"

        assert "statistics" in message


def test_invalid_mode(client):

    response = client.post(

        f"{PREFIX}/simulation/mode",

        json={"mode": "unknown"},
    )

    assert response.status_code == 422


def test_invalid_speed(client):

    response = client.post(

        f"{PREFIX}/simulation/speed",

        json={"factor": -1.0},
    )

    assert response.status_code == 422
