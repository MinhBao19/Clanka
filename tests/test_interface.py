import json
import re
import subprocess
import sys
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def interface(tmp_path):
    error_log = tmp_path / "server.log"
    args = [
        sys.executable, "-m", "interface", "--port", "0", "--record-only",
        "--output-dir", str(tmp_path / "recordings"),
    ]
    with error_log.open("w") as stderr, subprocess.Popen(
        args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr, text=True,
    ) as process:
        try:
            with DefaultSelector() as selector:
                selector.register(process.stdout, EVENT_READ)
                assert selector.select(timeout=30), error_log.read_text()
                startup = process.stdout.readline()
            match = re.search(r"http://(?:127\.0\.0\.1|localhost):\d+", startup)
            assert match, f"{startup}\n{error_log.read_text()}"
            base_url = match.group()

            def request(path, data=None, *, raw=False, headers=None):
                headers = headers or {}
                if data is not None:
                    data = json.dumps(data).encode()
                    headers = {"Content-Type": "application/json", **headers}
                with urlopen(Request(base_url + path, data=data, headers=headers), timeout=25) as response:
                    return response.read() if raw else json.load(response)

            yield request
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def scene_object(state, object_id):
    return next(obj for obj in state["scene"]["objects"] if obj["object_id"] == object_id)


def transform(x, y, z):
    return [[0, -1, 0, x], [1, 0, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def trajectory(state, recordings):
    revision_dir = Path(state["rerun"]["recording"]).parent.name
    path = next(recordings.rglob(f"{revision_dir}/trajectory.json"))
    return json.loads(path.read_text())


def test_interface_edits_and_runs_the_simulation(interface, tmp_path):
    assert b"<html" in interface("/", raw=True)
    initial = interface("/api/state")
    models = {model["id"]: model["available"] for model in initial["models"]}
    assert set(models) == {"offline", "jev", "openai"}
    assert models["offline"] is True
    assert initial["rerun"]["live"] is False

    test_part = {
        "object_id": "test_part", "tag": "part", "size_m": [0.07, 0.03, 0.01],
        "transform": [[1, 0, 0, 0.45], [0, 1, 0, 0.17], [0, 0, 1, 0.05], [0, 0, 0, 1]],
    }
    added = interface("/api/scene", {
        "revision": initial["revision"], "operation": "add", "object": test_part,
    })
    assert added["revision"] == initial["revision"] + 1
    assert scene_object(added, "test_part")["size_m"] == test_part["size_m"]

    moved_pose = transform(0.41, 0.15, 0.06)
    moved = interface("/api/scene", {
        "revision": added["revision"], "operation": "move", "object_id": "test_part",
        "transform": moved_pose,
    })
    assert moved["revision"] == added["revision"] + 1
    assert scene_object(moved, "test_part")["transform"] == moved_pose
    assert moved["rerun"]["recording"] != initial["rerun"]["recording"]

    ran = interface("/api/run", {
        "revision": moved["revision"], "command": "Move the glass to the coffee coaster.", "mode": "offline",
    })
    assert ran["revision"] == moved["revision"] + 1
    assert ran["last_event"]["status"] == "success", ran["last_event"]
    glass = scene_object(ran, "glass_1")
    assert glass["on_target_id"] == "coaster_1"
    assert glass["transform"] != scene_object(initial, "glass_1")["transform"]
    assert scene_object(ran, "test_part")["transform"] == moved_pose
    assert interface("/api/state") == ran

    artifacts = [tmp_path / "run.rrd", tmp_path / "run.rbl"]
    for path, field in zip(artifacts, ("recording", "blueprint")):
        data = interface(ran["rerun"][field], raw=True)
        assert data.startswith(b"RRF2")
        path.write_bytes(data)
    rerun = Path(sys.executable).with_name("rerun")
    if rerun.is_file():
        subprocess.run([str(rerun), "rrd", "verify", *(str(path) for path in artifacts)],
                       check=True, capture_output=True, timeout=10)

    deleted = interface("/api/scene", {
        "revision": ran["revision"], "operation": "delete", "object_id": "coaster_1",
    })
    assert deleted["revision"] == ran["revision"] + 1
    assert "coaster_1" not in {obj["object_id"] for obj in deleted["scene"]["objects"]}
    assert scene_object(deleted, "glass_1").get("on_target_id") is None

    motion = trajectory(ran, tmp_path / "recordings")
    snapshot = trajectory(deleted, tmp_path / "recordings")
    arm = motion["active_arm"]
    assert motion["samples"][-1]["object_poses"]["glass_1"] == glass["transform"]
    assert snapshot["samples"][0][arm]["positions_rad"] == motion["samples"][-1][arm]["positions_rad"]
    assert "coaster_1" not in snapshot["samples"][0]["object_poses"]


def test_interface_rejects_stale_and_invalid_mutations(interface):
    initial = interface("/api/state")
    delete = {"revision": initial["revision"], "operation": "delete", "object_id": "bin_1"}
    updated = interface("/api/scene", delete)

    with pytest.raises(HTTPError) as stale:
        interface("/api/scene", delete)
    with stale.value as response:
        assert response.code == 409
        conflict = json.load(response)
        assert conflict["error"] and conflict["state"] == updated

    with pytest.raises(HTTPError) as cross_origin:
        interface("/api/scene", {
            "revision": updated["revision"], "operation": "delete", "object_id": "glass_1",
        }, headers={"Origin": "https://example.com"})
    with cross_origin.value as response:
        assert response.code == 403

    with pytest.raises(HTTPError) as invalid:
        interface("/api/scene", {
            "revision": updated["revision"], "operation": "move", "object_id": "glass_1", "transform": [[1]],
        })
    with invalid.value as response:
        assert 400 <= response.code < 500
        assert json.load(response)["error"]
    assert interface("/api/state") == updated

    unavailable = interface("/api/run", {
        "revision": updated["revision"], "command": "Play a song.", "mode": "offline",
    })
    assert unavailable["last_event"]["status"] != "success"
    assert unavailable["scene"] == updated["scene"]
