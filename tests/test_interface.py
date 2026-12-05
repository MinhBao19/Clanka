import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from signal import SIGINT
from time import monotonic, sleep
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


def download_recording(request, recording, path):
    data = request(recording["recording"], raw=True)
    assert data.startswith(b"RRF2")
    path.write_bytes(data)
    reader = RrdReader(path)
    assert [entry.application_id for entry in reader.recordings()] == ["clanka"]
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


def completed_run(request, started):
    assert started["running"] and started["last_event"]["status"] == "running"
    deadline = monotonic() + 20
    state = started
    while state["running"] and monotonic() < deadline:
        sleep(0.1)
        state = request("/api/state")
    assert not state["running"], state["last_event"]
    return state


def test_interface_edits_and_runs_the_simulation(interface, tmp_path):
    assert b"<html" in interface("/", raw=True)
    assert b'<iframe src="/"' in interface("/window", raw=True)
    initial = interface("/api/state")
    models = {model["id"]: model["available"] for model in initial["models"]}
    assert set(models) == {"offline", "jev", "openai"}
    assert models["offline"] is True
    assert initial["rerun"]["live"] is False
    assert initial["rerun"]["recording_id"] == 1
    initial_recording = initial["rerun"]["recordings"][0]
    assert initial_recording == {
        "id": 1, "recording": initial["rerun"]["recording"], "blueprint": initial["rerun"]["blueprint"],
    }
    initial_reader = download_recording(interface, initial_recording, tmp_path / "initial.rrd")
    initial_id = initial_reader.recordings()[0].recording_id
    clock = ("/telemetry/sim/clock", "Scalars:scalars")
    clock_columns = {clock[0]: {clock[1]}}
    first_clock = recorded_rows(initial_reader, clock_columns)[clock]
    idle_clock = first_clock
    deadline = monotonic() + 4
    while len(idle_clock) < len(first_clock) + 6 and monotonic() < deadline:
        sleep(0.25)
        idle_reader = download_recording(interface, initial_recording, tmp_path / "idle.rrd")
        idle_clock = recorded_rows(idle_reader, clock_columns)[clock]
    new_times = sorted(set(time for time, _ in idle_clock) - set(time for time, _ in first_clock))
    assert len(new_times) >= 6
    assert new_times[5] - new_times[0] < 500_000_000
    assert interface("/api/state") == initial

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
    started = interface("/api/run", {
        "revision": moved["revision"], "command": command, "mode": "offline",
    })
    assert started["scene"] == moved["scene"]
    for path, payload in (
        ("/api/scene", {"operation": "delete", "object_id": "coaster_1"}),
        ("/api/recordings", {}),
    ):
        with pytest.raises(HTTPError) as running:
            interface(path, {"revision": started["revision"], **payload})
        with running.value as response:
            assert response.code == 409
            busy_state = json.load(response)["state"]
            assert busy_state["running"] and busy_state["rerun"] == initial["rerun"]
    motion = trajectory(started, tmp_path / "recordings")
    arm = motion["active_arm"]
    positions = f"/telemetry/baxter/{arm}/positions"
    early_positions = []
    deadline = monotonic() + 3
    while len(early_positions) < 2 and monotonic() < deadline:
        sleep(0.2)
        live_reader = download_recording(interface, initial_recording, tmp_path / "playing.rrd")
        early_positions = recorded_rows(live_reader, {positions: {"Scalars:scalars"}})[positions, "Scalars:scalars"]
    assert 1 < len(early_positions) < len(motion["samples"])
    assert interface("/api/state")["running"]
    ran = completed_run(interface, started)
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

    snapshot = trajectory(deleted, tmp_path / "recordings")
    assert motion["samples"][-1]["object_poses"]["glass_1"] == glass["transform"]
    assert snapshot["samples"][0][arm]["positions_rad"] == motion["samples"][-1][arm]["positions_rad"]
    assert "coaster_1" not in snapshot["samples"][0]["object_poses"]

    recording, blueprint = tmp_path / "controller.rrd", tmp_path / "controller.rbl"
    reader = download_recording(interface, initial_recording, recording)
    assert reader.recordings()[0].recording_id == initial_id
    data = interface(deleted["rerun"]["blueprint"], raw=True)
    assert data.startswith(b"RRF2")
    blueprint.write_bytes(data)
    trail_entities = ("/world/trails/objects", "/world/trails/tool_target", "/world/trails/tool_achieved")
    blueprint_reader = RrdReader(blueprint)
    trail_ranges = {}
    for chunk in blueprint_reader.stream(store=blueprint_reader.blueprints()[0]):
        for entity in trail_entities:
            if chunk.entity_path.endswith(f"{entity}/visualizers"):
                trail_ranges[entity] = chunk.to_record_batch()["VisibleTimeRanges:ranges"][0].as_py()
    assert trail_ranges == {
        path: [{"timeline": "sim_time", "range": {"start": -5_000_000_000, "end": 0}}]
        for path in trail_entities
    }
    rerun = Path(sys.executable).with_name("rerun")
    if rerun.is_file():
        subprocess.run([str(rerun), "rrd", "verify", str(recording), str(blueprint)],
                       check=True, capture_output=True, timeout=10)

    coaster = "/world/objects/coaster_1"
    inactive_arm = "left" if arm == "right" else "right"
    inactive_positions = f"/telemetry/baxter/{inactive_arm}/positions"
    events = "/events/controller"
    commands = "/events/timeline/01_command"
    models = "/events/timeline/04_model"
    metadata = "/metadata/controller"
    rows = recorded_rows(reader, {
        coaster: {"Clear:is_recursive", "Points3D:positions", "Transform3D:translation"},
        f"{coaster}/voxels": {"Clear:is_recursive", "Mesh3D:vertex_positions"},
        positions: {"Scalars:scalars"},
        inactive_positions: {"Scalars:scalars"},
        events: {"TextLog:text"},
        commands: {"StateChange:state"},
        models: {"StateChange:state"},
        metadata: {"TextDocument:text"},
        trail_entities[0]: {"LineStrips3D:strips", "LineStrips3D:labels"},
        trail_entities[1]: {"LineStrips3D:strips"},
        trail_entities[2]: {"LineStrips3D:strips"},
    })
    joint_times = sorted(time for time, _ in rows[positions, "Scalars:scalars"])
    assert len(set(joint_times)) == len(joint_times)
    assert 1 < len(joint_times) <= len(motion["samples"])
    assert joint_times[0] == 0
    assert len(rows[inactive_positions, "Scalars:scalars"]) == 1
    documents = [
        (time, json.loads(value[0])) for time, value in rows[metadata, "TextDocument:text"]
    ]
    by_revision = {document["event"]["revision"]: (time, document) for time, document in documents}
    started_time, run = by_revision[ran["revision"]]
    deleted_time, _ = by_revision[deleted["revision"]]
    assert 0 < started_time <= joint_times[-1] < deleted_time
    assert (started_time, [command]) in rows[commands, "StateChange:state"]
    assert (started_time, ["offline"]) in rows[models, "StateChange:state"]
    assert run["event"]["command"] == command
    assert run["scene"] == moved["scene"]
    assert run["decision"]["backend"] == "offline"
    assert run["decision"]["model"] == "offline"
    steps = run["decision"]["steps"]
    assert steps and all(step["instructions"] and step["selected"] in step["options"] for step in steps)
    assert run["plan"]["actions"]
    assert [value[0] for _, value in sorted(rows[events, "TextLog:text"])] == [
        state["last_event"]["message"] for state in (initial, added, moved, started, ran, deleted)
    ]
    for entity, geometry in ((coaster, "Points3D:positions"), (f"{coaster}/voxels", "Mesh3D:vertex_positions")):
        assert min(time for time, _ in rows[entity, geometry]) == 0
        assert rows[entity, "Clear:is_recursive"] == [(deleted_time, [False])]
    assert len(rows[coaster, "Transform3D:translation"]) == 1
    trails = rows[trail_entities[0], "LineStrips3D:labels"]
    part_time = next(time for time, labels in trails if "test_part" in labels)
    assert part_time == by_revision[moved["revision"]][0]
    assert deleted_time - part_time > 5_000_000_000  # the RRD retains older trail segments
    assert any("glass_1" in labels for _, labels in trails)
    for entity in trail_entities:
        assert rows[entity, "LineStrips3D:strips"]

    restarted = interface("/api/recordings", {"revision": deleted["revision"]})
    assert restarted["revision"] == deleted["revision"] + 1
    assert restarted["scene"] == deleted["scene"] and not restarted["running"]
    assert restarted["rerun"]["live"] == initial["rerun"]["live"]
    assert restarted["rerun"]["recording_id"] == 2
    archived, active = restarted["rerun"]["recordings"]
    assert archived == initial_recording
    assert active == {
        "id": 2, "recording": restarted["rerun"]["recording"], "blueprint": restarted["rerun"]["blueprint"],
    }
    assert active["recording"] != archived["recording"] and active["blueprint"] != archived["blueprint"]
    assert interface(archived["blueprint"], raw=True) == data

    archived_path = tmp_path / "archived.rrd"
    archived_reader = download_recording(interface, archived, archived_path)
    assert archived_reader.recordings()[0].recording_id == initial_id
    archived_rows = recorded_rows(archived_reader, {commands: {"StateChange:state"}, **clock_columns})
    assert (started_time, [command]) in archived_rows[commands, "StateChange:state"]
    archived_clock = sorted(archived_rows[clock])

    active_path = tmp_path / "next.rrd"
    active_reader = download_recording(interface, active, active_path)
    assert active_reader.recordings()[0].recording_id != initial_id
    active_rows = recorded_rows(active_reader, {
        positions: {"Scalars:scalars"}, metadata: {"TextDocument:text"}, **clock_columns,
    })
    assert len(active_rows[positions, "Scalars:scalars"]) == 1
    first_time, first_pose = active_rows[positions, "Scalars:scalars"][0]
    assert first_time == 0 and first_pose == pytest.approx(motion["samples"][-1][arm]["positions_rad"])
    initial_time, document = active_rows[metadata, "TextDocument:text"][0]
    assert initial_time == 0 and json.loads(document[0])["scene"] == restarted["scene"]

    next_clock = active_rows[clock]
    deadline = monotonic() + 4
    while len(next_clock) <= len(active_rows[clock]) and monotonic() < deadline:
        sleep(0.5)
        active_reader = download_recording(interface, active, active_path)
        next_clock = recorded_rows(active_reader, clock_columns)[clock]
    assert len(next_clock) > len(active_rows[clock])
    archived_reader = download_recording(interface, archived, archived_path)
    assert sorted(recorded_rows(archived_reader, clock_columns)[clock]) == archived_clock
    if rerun.is_file():
        subprocess.run([str(rerun), "rrd", "verify", str(archived_path), str(active_path)],
                       check=True, capture_output=True, timeout=10)


def test_shuffle_seats_props_and_keeps_rerun_in_sync(interface, tmp_path):
    initial = interface("/api/state")
    assert b'id="shuffle"' in interface("/", raw=True)
    tabletop = initial["tabletop"]
    assert tabletop["frame_id"] == "base"

    extra = {"object_id": "custom", "tag": "tool", "size_m": [0.03, 0.04, 0.05],
             "transform": transform(0.48, 0.06, 0.3), "poured_into_target_id": "glass_1"}
    added = interface("/api/scene", {"revision": initial["revision"], "operation": "add",
                                     "object": extra, "place_on_table": True})
    placed = scene_object(added, "custom")["transform"]
    assert placed[:2] == transform(0.48, 0.06, 0.025)[:2]
    assert placed[2] == pytest.approx([0, 0, 1, 0.025])
    assert scene_object(added, "custom")["poured_into_target_id"] == "glass_1"

    previous = added
    for _ in range(2):
        shuffled = interface("/api/scene", {"revision": previous["revision"], "operation": "shuffle"})
        assert shuffled["revision"] == previous["revision"] + 1
        assert shuffled["rerun"] == initial["rerun"]
        assert shuffled["last_event"]["message"] == "Shuffled objects on the table."
        objects = shuffled["scene"]["objects"]
        assert len(objects) == len(added["scene"]["objects"])
        for obj in objects:
            prior = scene_object(previous, obj["object_id"])
            assert obj["tag"] == prior["tag"] and obj["size_m"] == prior["size_m"]
            assert obj["transform"] != prior["transform"]
            x, y, z = [row[3] for row in obj["transform"][:3]]
            w, d, h = obj["size_m"]
            assert z - h / 2 == pytest.approx(tabletop["height_m"])
            assert tabletop["x_limits_m"][0] <= x - w / 2 <= x + w / 2 <= tabletop["x_limits_m"][1]
            assert tabletop["y_limits_m"][0] <= y - d / 2 <= y + d / 2 <= tabletop["y_limits_m"][1]
        for first, second in combinations(objects, 2):
            assert any(abs(first["transform"][i][3] - second["transform"][i][3])
                       >= (first["size_m"][i] + second["size_m"][i]) / 2 for i in (0, 1))
        assert scene_object(shuffled, "custom")["poured_into_target_id"] is None
        previous = shuffled

    sample = trajectory(shuffled, tmp_path / "recordings")["samples"][0]
    reader = download_recording(interface, shuffled["rerun"], tmp_path / "shuffled.rrd")
    table = next(chunk.to_record_batch() for chunk in reader.stream() if chunk.entity_path == "/world/table")
    center = table["Boxes3D:centers"][0].as_py()[0]
    half_size = table["Boxes3D:half_sizes"][0].as_py()[0]
    assert center[2] + half_size[2] == pytest.approx(tabletop["height_m"])
    paths = {f"/world/objects/{obj['object_id']}": obj for obj in objects}
    component = "Transform3D:translation"
    rows = recorded_rows(reader, {path: {component} for path in paths})
    for path, obj in paths.items():
        assert sample["object_poses"][obj["object_id"]] == obj["transform"]
        _, position = max(rows[path, component])
        assert position[0] == pytest.approx([row[3] for row in obj["transform"][:3]])


def test_controller_instances_get_distinct_recordings(tmp_path):
    recording_ids = []
    for index in range(2):
        with serve_interface(tmp_path) as request:
            state = request("/api/state")
            reader = download_recording(request, state["rerun"], tmp_path / f"instance-{index}.rrd")
            recording_ids.append(reader.recordings()[0].recording_id)
    assert recording_ids[0] != recording_ids[1]
    saved = (tmp_path / "recordings").glob("session-*/recordings/1/*.rrd")
    assert sorted(RrdReader(path).recordings()[0].recording_id for path in saved) == sorted(recording_ids)


def test_interface_stops_and_resumes_the_same_simulation(interface, tmp_path):
    initial = interface("/api/state")
    assert initial["simulation_running"] and not initial["running"]
    initial_pid = initial["simulation_pid"]
    assert type(initial_pid) is int and initial_pid > 0
    os.kill(initial_pid, 0)
    clock = ("/telemetry/sim/clock", "Scalars:scalars")
    joints = ("/telemetry/baxter/right/positions", "Scalars:scalars")
    components = {path: {component} for path, component in (clock, joints)}
    recording_path = tmp_path / "simulation.rrd"

    def capture(state):
        reader = download_recording(interface, state["rerun"], recording_path)
        rows = recorded_rows(reader, components)
        return reader.recordings()[0].recording_id, {key: sorted(rows[key]) for key in (clock, joints)}

    def toggle(state, running):
        updated = interface("/api/simulation", {"revision": state["revision"], "running": running})
        assert updated["simulation_running"] is running
        for key in ("revision", "scene", "running", "rerun"):
            assert updated[key] == state[key]
        pid = updated["simulation_pid"]
        if running:
            assert type(pid) is int and pid > 0
            os.kill(pid, 0)
        else:
            assert pid is None
            with pytest.raises(ProcessLookupError):
                os.kill(state["simulation_pid"], 0)
        return updated

    def wait_for_samples(state, key, current_count):
        deadline = monotonic() + 4
        while monotonic() < deadline:
            _, rows = capture(state)
            if len(rows[key]) > current_count:
                return
            sleep(0.15)
        pytest.fail(f"Expected new samples at {key[0]}")

    stopped = toggle(initial, False)
    recording_id, idle_rows = capture(stopped)
    sleep(0.3)  # Allow several idle heartbeats if the simulator is still running.
    assert capture(stopped) == (recording_id, idle_rows)
    assert interface("/api/state") == stopped

    command = {"command": "Move the glass to the coffee coaster.", "mode": "offline"}
    with pytest.raises(HTTPError) as disabled:
        interface("/api/run", {"revision": stopped["revision"], **command})
    with disabled.value as response:
        assert response.code == 409 and json.load(response)["state"] == stopped

    resumed = toggle(stopped, True)
    assert resumed["simulation_pid"] != initial_pid
    wait_for_samples(resumed, clock, len(idle_rows[clock]))
    started = interface("/api/run", {"revision": resumed["revision"], **command})
    assert started["simulation_running"] and started["running"]
    assert started["simulation_pid"] == resumed["simulation_pid"]
    wait_for_samples(started, joints, len(idle_rows[joints]))

    paused = toggle(started, False)
    current_id, frozen_rows = capture(paused)
    assert current_id == recording_id and len(frozen_rows[joints]) > len(idle_rows[joints])
    sleep(0.6)  # Allow several playback ticks while stopped.
    assert capture(paused) == (recording_id, frozen_rows)
    assert interface("/api/state") == paused

    resumed = toggle(paused, True)
    assert resumed["simulation_pid"] not in (initial_pid, started["simulation_pid"])
    finished = completed_run(interface, started)
    assert finished["simulation_running"] and finished["revision"] == resumed["revision"]
    assert finished["simulation_pid"] == resumed["simulation_pid"]
    assert finished["last_event"]["status"] == "success"
    assert finished["rerun"] == initial["rerun"]
    assert scene_object(finished, "glass_1")["on_target_id"] == "coaster_1"
    current_id, final_rows = capture(finished)
    assert current_id == recording_id
    assert final_rows[joints][:len(frozen_rows[joints])] == frozen_rows[joints]
    motion = trajectory(finished, tmp_path / "recordings")
    assert final_rows[joints][-1][1] == pytest.approx(motion["samples"][-1]["right"]["positions_rad"])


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


def test_interface_warns_without_playing_rejected_commands(interface, tmp_path):
    initial = interface("/api/state")
    assert b'id="command-warning"' in interface("/", raw=True)
    started = interface("/api/run", {
        "revision": initial["revision"], "command": "Move the glass to the coffee coaster.", "mode": "offline",
    })
    completed = completed_run(interface, started)
    report = completed["last_event"]["validation"]
    assert report["playback_completed"]
    assert report["consumed_samples"] == report["expected_samples"]
    saved = next((tmp_path / "recordings").rglob(f"{completed['revision']:06d}/validation.json"))
    assert json.loads(saved.read_text()) == report
    for command, expected_code in (
        ("Move the glass to the coffee coaster.", "already_satisfied"),
        ("Play a song.", "unsupported"),
        ("Move the spoon to the coffee coaster.", "clarification_required"),
        ("Put the coffee coaster into the bin.", "motion_not_executable"),
    ):
        rejected = interface("/api/run", {"revision": completed["revision"], "command": command, "mode": "offline"})
        assert not rejected["running"]
        assert rejected["scene"] == completed["scene"]
        assert rejected["last_event"]["warning"]["code"] == expected_code
        assert trajectory(rejected, tmp_path / "recordings")["samples"][0]["right"] == trajectory(completed, tmp_path / "recordings")["samples"][-1]["right"]
        completed = rejected
    glass = scene_object(completed, "glass_1")
    pose = json.loads(json.dumps(glass["transform"]))
    pose[0][3] = 4
    moved = interface("/api/scene", {"revision": completed["revision"], "operation": "move", "object_id": "glass_1", "transform": pose})
    rejected = interface("/api/run", {"revision": moved["revision"], "command": "Wave the glass around.", "mode": "offline"})
    assert not rejected["running"] and rejected["scene"] == moved["scene"]
    assert rejected["last_event"]["warning"]["code"] == "motion_not_executable"
    assert "action 0" in rejected["last_event"]["message"]
