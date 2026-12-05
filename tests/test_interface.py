import json
import re
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from signal import SIGINT
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from rerun.chunk import RrdReader


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def serve_interface(tmp_path):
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
            if process.poll() is None:
                process.send_signal(SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture
def interface(tmp_path):
    with serve_interface(tmp_path) as request:
        yield request


def scene_object(state, object_id):
    return next(obj for obj in state["scene"]["objects"] if obj["object_id"] == object_id)


def transform(x, y, z):
    return [[0, -1, 0, x], [1, 0, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def trajectory(state, recordings):
    revision_dir = f"{state['revision']:06d}"
    path = next(recordings.rglob(f"{revision_dir}/trajectory.json"))
    return json.loads(path.read_text())


def download_recording(request, state, path):
    data = request(state["rerun"]["recording"], raw=True)
    assert data.startswith(b"RRF2")
    path.write_bytes(data)
    reader = RrdReader(path)
    assert len(reader.recordings()) == 1
    return reader


def recorded_rows(reader, components):
    rows = defaultdict(list)
    for chunk in reader.stream():
        if chunk.entity_path not in components:
            continue
        batch = chunk.to_record_batch()
        for component in components[chunk.entity_path]:
            if component in batch.schema.names:
                assert "sim_time" in batch.schema.names
                times = batch["sim_time"].cast("int64").to_pylist()
                values = batch[component].to_pylist()
                rows[chunk.entity_path, component].extend(
                    (time, value) for time, value in zip(times, values) if value is not None
                )
    return rows


def test_interface_edits_and_runs_the_simulation(interface, tmp_path):
    assert b"<html" in interface("/", raw=True)
    initial = interface("/api/state")
    models = {model["id"]: model["available"] for model in initial["models"]}
    assert set(models) == {"offline", "jev", "openai"}
    assert models["offline"] is True
    assert initial["rerun"]["live"] is False
    initial_reader = download_recording(interface, initial, tmp_path / "initial.rrd")
    initial_id = initial_reader.recordings()[0].recording_id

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

    command = "Move the glass to the coffee coaster."
    ran = interface("/api/run", {
        "revision": moved["revision"], "command": command, "mode": "offline",
    })
    assert ran["revision"] == moved["revision"] + 1
    assert ran["last_event"]["status"] == "success", ran["last_event"]
    glass = scene_object(ran, "glass_1")
    assert glass["on_target_id"] == "coaster_1"
    assert glass["transform"] != scene_object(initial, "glass_1")["transform"]
    assert scene_object(ran, "test_part")["transform"] == moved_pose
    assert interface("/api/state") == ran

    deleted = interface("/api/scene", {
        "revision": ran["revision"], "operation": "delete", "object_id": "coaster_1",
    })
    assert deleted["revision"] == ran["revision"] + 1
    assert "coaster_1" not in {obj["object_id"] for obj in deleted["scene"]["objects"]}
    assert scene_object(deleted, "glass_1").get("on_target_id") is None
    for revision in (added, moved, ran, deleted):
        assert revision["rerun"] == initial["rerun"]

    motion = trajectory(ran, tmp_path / "recordings")
    snapshot = trajectory(deleted, tmp_path / "recordings")
    arm = motion["active_arm"]
    assert motion["samples"][-1]["object_poses"]["glass_1"] == glass["transform"]
    assert snapshot["samples"][0][arm]["positions_rad"] == motion["samples"][-1][arm]["positions_rad"]
    assert "coaster_1" not in snapshot["samples"][0]["object_poses"]

    recording, blueprint = tmp_path / "controller.rrd", tmp_path / "controller.rbl"
    reader = download_recording(interface, deleted, recording)
    assert reader.recordings()[0].recording_id == initial_id
    data = interface(deleted["rerun"]["blueprint"], raw=True)
    assert data.startswith(b"RRF2")
    blueprint.write_bytes(data)
    rerun = Path(sys.executable).with_name("rerun")
    if rerun.is_file():
        subprocess.run([str(rerun), "rrd", "verify", str(recording), str(blueprint)],
                       check=True, capture_output=True, timeout=10)

    coaster = "/world/objects/coaster_1"
    positions = f"/telemetry/baxter/{arm}/positions"
    events = "/events/controller"
    commands = "/events/timeline/01_command"
    models = "/events/timeline/04_model"
    metadata = "/metadata/controller"
    rows = recorded_rows(reader, {
        coaster: {"Clear:is_recursive", "Points3D:positions", "Transform3D:translation"},
        f"{coaster}/voxels": {"Clear:is_recursive", "Mesh3D:vertex_positions"},
        positions: {"Scalars:scalars"},
        events: {"TextLog:text"},
        commands: {"StateChange:state"},
        models: {"StateChange:state"},
        metadata: {"TextDocument:text"},
    })
    joint_times = sorted(time for time, _ in rows[positions, "Scalars:scalars"])
    assert len(set(joint_times)) == len(joint_times) == len(motion["samples"]) + 4
    assert joint_times[0] == 0
    assert any(value == [command] and 0 < time < joint_times[-1]
               for time, value in rows[commands, "StateChange:state"])
    assert (joint_times[3], ["offline"]) in rows[models, "StateChange:state"]
    documents = {time: json.loads(value[0]) for time, value in rows[metadata, "TextDocument:text"]}
    run = documents[joint_times[3]]
    assert run["event"]["command"] == command
    assert run["scene"] == moved["scene"]
    assert run["decision"]["backend"] == "offline"
    assert run["decision"]["model"] == "offline"
    steps = run["decision"]["steps"]
    assert steps and all(step["instructions"] and step["selected"] in step["options"] for step in steps)
    assert run["plan"]["actions"]
    assert sorted(rows[events, "TextLog:text"]) == [
        (time, [state["last_event"]["message"]])
        for time, state in zip((joint_times[0], joint_times[1], joint_times[2], joint_times[3], joint_times[-1]),
                               (initial, added, moved, ran, deleted))
    ]
    for entity, geometry in ((coaster, "Points3D:positions"), (f"{coaster}/voxels", "Mesh3D:vertex_positions")):
        assert min(time for time, _ in rows[entity, geometry]) == 0
        assert rows[entity, "Clear:is_recursive"] == [(joint_times[-1], [False])]
    assert max(time for time, _ in rows[coaster, "Transform3D:translation"]) < joint_times[-1]


def test_controller_instances_get_distinct_recordings(tmp_path):
    recording_ids = []
    for index in range(2):
        with serve_interface(tmp_path) as request:
            state = request("/api/state")
            reader = download_recording(request, state, tmp_path / f"instance-{index}.rrd")
            recording_ids.append(reader.recordings()[0].recording_id)
    assert recording_ids[0] != recording_ids[1]
    saved = (tmp_path / "recordings").glob("session-*/*.rrd")
    assert sorted(RrdReader(path).recordings()[0].recording_id for path in saved) == sorted(recording_ids)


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
