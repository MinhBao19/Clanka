from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import pytest

from interface.demo_udp import DemoUDPClient
from interface.hardware import Program
from tools.digital_twin.core import ArmGate, JOINTS
from tools.digital_twin.joint_udp import command_server


@pytest.fixture
def demo_agent(monkeypatch):
    secret = "demo-udp-loopback-test-key-12345678"
    lease = "a" * 32
    monkeypatch.setenv("BAXTER_TWIN_TOKEN", secret)
    gate = ArmGate(dict.fromkeys(JOINTS, [-2., 2.]), allow_motion=True)
    actual = dict.fromkeys(JOINTS, 0.)
    requests = []

    def call(_base, path, key, payload=None, *, timeout):
        assert key == secret
        requests.append((path, payload))
        with gate.lock:
            now = monotonic()
            if path == "/state":
                gate.feedback(gate.target or actual, now)
                gate.enabled, gate.assembly_at = True, now
                gate.cuff = dict.fromkeys(("left", "right"), (False, now))
                return {
                    "instance": "demo-test", "sequence": len(requests), "ready": True, "allow_motion": True,
                    "session": gate.session, "fault": None, "feedback_age": 0., "positions": gate.actual,
                    "limits": gate.limits, "grippers": {},
                }
            if path == "/arm":
                assert payload == {"transport": "udp"}
                gate.begin(lease, now, transport="udp")
                return {"session": lease}
            assert path == "/stop" and payload == {"session": lease}
            gate.stop()
            return {"accepted": True}

    monkeypatch.setattr("interface.hardware.call", call)
    server = command_server(("127.0.0.1", 0), gate, secret)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        client = DemoUDPClient(8766)
        client.address = server.server_address
        names = {side: [name for name in JOINTS if name.startswith(side + "_")] for side in ("left", "right")}
        client.model = SimpleNamespace(joint_names_by_arm=names, self_contact=lambda *_: None)
        yield client, gate, requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_demo_sends_reviewed_full_joint_poses_and_waits_for_measured_feedback(demo_agent):
    client, gate, requests = demo_agent
    initial = client.feedback()
    start = initial["positions"]
    goal = {**start, "left_s0": 0.03, "right_s0": -0.03}
    samples = []
    client.execute(Program({}, initial, [start, goal], {}), Event(),
                   on_feedback=lambda index, target, state: samples.append((index, target, state["positions"])))
    assert samples == [(0, start, start), (1, goal, start), (1, goal, goal)]
    assert [path for path, _ in requests if path != "/state"] == ["/arm", "/stop"]
    assert gate.session is None


def test_demo_releases_the_drive_lease_after_udp_target_rejection(demo_agent):
    client, gate, requests = demo_agent
    initial = client.feedback()
    start = initial["positions"]
    gate.limits["right_s0"] = [-0.01, 0.01]
    goal = {**start, "right_s0": 0.03}
    with pytest.raises(RuntimeError, match="Joint outside URDF limits"):
        client.execute(Program({}, initial, [start, goal], {}), Event())
    assert requests[-1][0] == "/stop"
    assert gate.session is None


def test_demo_releases_the_drive_lease_on_cancel(demo_agent):
    client, gate, requests = demo_agent
    initial = client.feedback()
    start = initial["positions"]
    goal = {**start, "right_s0": 0.03}
    cancel = Event()
    samples = []

    def on_feedback(index, *_):
        samples.append(index)
        cancel.set()

    with pytest.raises(RuntimeError, match="cancelled"):
        client.execute(Program({}, initial, [start, goal], {}), cancel, on_feedback=on_feedback)
    assert samples == [0]
    assert requests[-1][0] == "/stop"
    assert gate.session is None
