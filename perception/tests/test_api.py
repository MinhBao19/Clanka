import time

from fastapi.testclient import TestClient
from clanka_perception.api import ObservationStore, create_app
from clanka_perception.mock import MockPerception

def make_client(scenario="normal"):
    mock = MockPerception(scenario=scenario)
    mock.start()

    store = ObservationStore()
    store.update(mock.update())

    app = create_app(store, mode="mock")

    return TestClient(app), store

def test_health():
    client, _ = make_client()
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_scene():
    client, _ = make_client()
    response = client.get("/scene")

    assert response.status_code == 200
    assert len(response.json()["objects"]) == 2

def test_get_can():
    client, _ = make_client()
    response = client.get("/objects/soda_can")

    assert response.status_code == 200
    assert response.json()["label"] == "soda_can"

def test_missing_can():
    client, _ = make_client("missing_can")
    response = client.get("/objects/soda_can")

    assert response.status_code == 404

def test_empty_scene():
    client, _ = make_client("empty")
    response = client.get("/scene")

    assert response.status_code == 200
    assert response.json()["objects"] == []

def test_stale_observation():
    client, store = make_client()

    observation = store.get()
    observation["timestamp"] = time.time() - 10
    store.update(observation)

    assert client.get("/scene").status_code == 503

def test_mock_execution_disabled():
    client, _ = make_client()
    scene = client.get("/scene").json()

    assert scene["simulated"] is True
    assert scene["execution_allowed"] is False

    for obj in scene["objects"]:
        assert obj["execution_allowed"] is False

def test_unavailable_observation():
    store = ObservationStore()
    client = TestClient(create_app(store))

    assert client.get("/scene").status_code == 503