"""Exercise hardware confirmation and measured feedback without a ROS robot."""

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from urllib.error import HTTPError

import pytest
import numpy as np

from interface.__main__ import ControllerHandler
from interface.hardware import Calibration, HardwareClient, Program
from interface.session import ControllerSession
from motion.kinematics import BaxterKinematics
from tools.digital_twin.http_util import call, read_json, reply


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield server, f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def mock_baxter(monkeypatch):
    secret = "mock-baxter-secret-for-local-tests"
    monkeypatch.setenv("BAXTER_TWIN_TOKEN", secret)
    model = BaxterKinematics("right")
    angles = {name: float(value) for side, names in model.joint_names_by_arm.items()
              for name, value in zip(names, model.start_positions[side])}
    limits = {name: model.mj_model.joint(name).range.tolist() for name in angles}
    grip = dict(opening=1., usable=True, ready=True, moving=False, gripping=False, released=True, command="")
    state = dict(instance="mock-baxter", sequence=0, session=None, positions=angles, limits=limits,
                 feedback_age=0.001, ready=True, allow_motion=True, fault=None, grippers={"right": grip})
    events = []
    pending = []

    class Agent(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            assert self.path == "/state"
            assert self.headers["Authorization"] == f"Bearer {secret}"
            state["sequence"] += 1
            if pending and state["sequence"] >= pending[0][0]:
                _, opening, command = pending.pop(0)
                grip.update(opening=opening, moving=False, gripping=not opening, released=bool(opening), command=command)
            reply(self, 200, state)

        def do_POST(self):
            assert self.headers["Authorization"] == f"Bearer {secret}"
            body = read_json(self)
            events.append((self.path, body))
            if self.path == "/arm":
                assert body == {"arm": "right", "instance": state["instance"], "positions": angles}
                state["session"] = "mock-lease"
                reply(self, 200, {"session": state["session"]})
            elif self.path == "/command":
                assert body["session"] == state["session"]
                target = body["positions"]
                assert target.keys() == set(model.joint_names)
                if pending:
                    assert all(angles[name] == value for name, value in target.items())
                angles.update(target)
                result = {"accepted": True}
                if "gripper_open" in body:
                    command = f"mock-gripper-{len(events)}"
                    grip["moving"] = True
                    pending.append((state["sequence"] + 3, body["gripper_open"], command))
                    result["gripper_command"] = command
                reply(self, 200, result)
            else:
                assert self.path == "/stop" and body == {"session": state["session"]}
                state["session"] = None
                reply(self, 200, {"accepted": True})

    with serve(Agent) as (server, _):
        yield server.server_port, model, state, events


def wait_for(check, timeout=25):
    end = monotonic() + timeout
    while monotonic() < end:
        if result := check():
            return result
        sleep(0.05)
    pytest.fail("Timed out waiting for controller state")


def test_calibration_from_three_measured_points(tmp_path):
    path = tmp_path / "calibration.json"
    data = {"frame_id": "table", "origin_in_base_m": [0.4, 0.1, -0.2],
            "x_point_in_base_m": [0.4, 0.4, -0.2], "y_point_in_base_m": [0.2, 0.1, -0.2],
            "tcp_bounds_m": [[-0.1, 0.3], [-0.1, 0.3], [0, 0.5]]}
    path.write_text(json.dumps(data), encoding="utf-8")
    calibration = Calibration.load(path)
    np.testing.assert_allclose(calibration.base_from_frame, [[0, -1, 0, 0.4], [1, 0, 0, 0.1],
                                                            [0, 0, 1, -0.2], [0, 0, 0, 1]])
    with pytest.raises(ValueError, match="scene frame"):
        calibration.scene({"frame_id": "base"})
    data["y_point_in_base_m"] = data["x_point_in_base_m"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="non-collinear"):
        Calibration.load(path)


@pytest.mark.parametrize("follow_only", [False, True])
def test_controller_preview_confirmation_and_stop(mock_baxter, tmp_path, follow_only):
    port, _, state, events = mock_baxter
    if follow_only:
        state.update(allow_motion=False, ready=False, grippers={})
    scene = json.loads((ROOT / "reasoning" / "demo_scene.json").read_text(encoding="utf-8"))
    scene["frame_id"] = "test-table"
    scene["objects"][0]["transform"][0][3] = 0.55
    scene["objects"][0]["transform"][1][3] = -0.38
    config = tmp_path / "calibration.json"
    config.write_text(json.dumps({"frame_id": "test-table", "base_from_frame": [[1, 0, 0, 0], [0, 1, 0, 0],
                                [0, 0, 1, 0], [0, 0, 0, 1]], "tcp_bounds_m": [[0, 1.3], [-1, 1], [0, 0.7]]}))
    calibration = Calibration.load(config)
    controller = ControllerSession(calibration.scene(scene), arm="right", output_dir=tmp_path,
                                   connect_url=None, calibration=calibration, hardware_port=port)
    try:
        with serve(ControllerHandler) as (server, base):
            server.controller = controller

            def request(path, body=None):
                return call(base, path, "", body, timeout=15)

            queued = request("/api/hardware/preview", {"revision": 0, "mode": "offline", "command": "Move the glass 5 cm left"})
            assert queued["running"] and not events
            def get_preview():
                value = request("/api/state")
                return value if not value["running"] else None

            ready = wait_for(get_preview)
            assert ready["hardware"]["preview"] is not None, ready["last_event"]
            assert not events
            review = {"revision": ready["revision"], "preview_id": ready["hardware"]["preview"]["id"], "confirmed": True}
            with pytest.raises(HTTPError) as rejected:
                request("/api/hardware/execute", {**review, "confirmed": False})
            assert rejected.value.code == 400 and not events
            running = request("/api/hardware/execute", review)
            assert running["hardware"]["running"]
            if follow_only:
                stopped = wait_for(get_preview)
                assert stopped["last_event"]["status"] == "error"
                assert "motion disabled" in stopped["last_event"]["message"]
                assert not events
                return
            wait_for(lambda: any(path == "/command" for path, _ in events))
            request("/api/hardware/stop", {"revision": running["revision"]})
            stopped = wait_for(get_preview)
            assert stopped["last_event"]["message"] == "Hardware run cancelled."
            assert stopped["hardware"]["preview"] is None
            assert stopped["scene"] == ready["scene"]
            assert events[-1][0] == "/stop" and state["session"] is None
            with pytest.raises(HTTPError) as consumed:
                request("/api/hardware/execute", {**review, "revision": stopped["revision"]})
            assert consumed.value.code == 400
    finally:
        controller.close()


def test_waits_for_grasp_and_release(mock_baxter):
    port, model, state, events = mock_baxter
    client = HardwareClient("right", model.joint_names_by_arm, port)
    start = client.feedback()
    first = {name: start["positions"][name] for name in model.joint_names}
    later = {**first, "right_s0": first["right_s0"] + 0.004}
    client.execute(Program({}, start, [first, first, later, later], {1: 0, 3: 1}), Event())
    assert [body["gripper_open"] for path, body in events if "gripper_open" in body] == [0, 1]
    assert state["grippers"]["right"]["released"]
    assert events[-1][0] == "/stop"


def test_refuses_to_arm_after_baxter_moves(mock_baxter):
    port, model, state, events = mock_baxter
    client = HardwareClient("right", model.joint_names_by_arm, port)
    start = client.feedback()
    state["positions"]["right_s0"] += 0.1
    with pytest.raises(RuntimeError, match="moved or restarted"):
        client.execute(Program({}, start, [], {}), Event())
    assert not events


def test_inhibited_feedback_names_the_failed_safety_check(mock_baxter):
    port, model, state, events = mock_baxter
    client = HardwareClient("right", model.joint_names_by_arm, port)
    state.update(ready=False, readiness_issues=["Left lower-cuff feedback is missing or stale"])
    with pytest.raises(RuntimeError, match="Left lower-cuff feedback is missing or stale"):
        client.feedback()
    assert not events


def test_stale_joint_feedback_blocks_preview(mock_baxter):
    port, model, state, events = mock_baxter
    client = HardwareClient("right", model.joint_names_by_arm, port)
    state.update(allow_motion=False, feedback_age=1.0)
    with pytest.raises(RuntimeError, match="joint feedback is stale"):
        client.preview_feedback()
    assert not events
