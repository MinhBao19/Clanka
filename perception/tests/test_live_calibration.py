from time import time

import numpy as np
from fastapi.testclient import TestClient

from clanka_perception.api import ObservationStore, create_app
from clanka_perception.calibration import rigid_transform
from clanka_perception.depth.geometric import GeometricDepthEstimator
from clanka_perception.pipeline import PerceptionPipeline
from clanka_perception.camera import CameraFrame
from clanka_perception.schemas import Detection


def test_pitched_camera_and_off_center_principal_point():
    # Optical centre of a 0.14 m upright test object at 0.8 m depth.
    center = np.array([0.12, 0.05, 0.8])
    up = np.array([0.0, -0.8, -0.6])
    top, base = center + 0.07 * up, center - 0.07 * up
    u = 300 + 500 * center[0] / center[2]
    y_top, y_base = [180 + 420 * p[1] / p[2] for p in (top, base)]
    estimator = GeometricDepthEstimator(
        420, 640, 400, {"soda_can": {"height_m": 0.14}}, fx=500, cx=300, cy=180
    )
    detection = Detection("soda_can", "soda can", 0.9, (u - 15, y_top, u + 15, y_base))
    position = estimator.estimate(detection, 640, 400, up)
    assert position.valid
    np.testing.assert_allclose(position.camera_position_m, center, atol=1e-6)
    assert not estimator.estimate(detection, 1280, 800, up).valid


def test_calibrated_frame_publishes_all_targets(monkeypatch):
    objects = {"cup": {"height_m": 0.1, "diameter_m": 0.08}}
    detection = Detection("cup", "paper cup", 0.9, (290, 175, 350, 225))
    pipeline = PerceptionPipeline.__new__(PerceptionPipeline)
    pipeline.running = True
    pipeline.objects = objects
    source = CameraFrame("test", time(), 1, np.zeros((400, 640, 3), dtype=np.uint8))
    from clanka_perception.tracker import ObjectTracker

    pipeline.tracker = ObjectTracker()
    from types import SimpleNamespace

    pipeline.camera = SimpleNamespace(read=lambda: source)
    pipeline.detector = SimpleNamespace(detect=lambda _: [detection])
    estimator = GeometricDepthEstimator(400, 640, 400, objects)
    transform = rigid_transform([[0, 0, 1, 0.1], [-1, 0, 0, 0], [0, -1, 0, 0.5], [0, 0, 0, 1]])
    monkeypatch.setattr(pipeline, "frame_calibration", lambda _: (estimator, transform, None))
    observation = pipeline.update()
    obj = observation["objects"][0]
    assert obj["position_valid"] and obj["coordinate_frame"] == "baxter_base"
    assert obj["id"] == "cup_1"
    np.testing.assert_allclose(obj["center_position_m"], [0.9, 0.0, 0.5])
    np.testing.assert_allclose(obj["base_position_m"], [0.9, 0.0, 0.45])
    np.testing.assert_allclose(obj["opening_center_m"], obj["top_center_m"])

    store = ObservationStore()
    client = TestClient(create_app(store, mode="live"))
    store.update(observation)
    scene = client.get("/reasoning-scene").json()
    assert scene["frame_id"] == "base" and scene["execution_allowed"] is False
    assert scene["objects"][0]["tag"] == "cup"
    assert scene["objects"][0]["size_m"] == [0.08, 0.08, 0.1]
    observation["coordinate_frame"] = "camera_optical"
    store.update(observation)
    assert client.get("/reasoning-scene").status_code == 503
    observation["timestamp"] = time() + 10
    store.update(observation)
    assert client.get("/scene").status_code == 503
