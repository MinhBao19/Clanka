from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rerun")

from rerun.chunk import RrdReader

from motion.rerun_export import ControllerRecording, _sample_batch, _states, export_rerun


def test_live_window_limits_backlog_and_recovers_at_latest_pose(tmp_path, monkeypatch):
    import rerun as rr
    from motion import rerun_export as exporter
    from motion.kinematics import BaxterKinematics
    from motion.trajectory import compile_trajectory

    now = [0.]
    monkeypatch.setattr(exporter, "monotonic", lambda: now[0])
    progress = SimpleNamespace(acknowledged=0, close=lambda: None)
    monkeypatch.setattr(exporter, "_ViewerProgress", lambda url, recording_id: progress)
    live_path = tmp_path / "preview.rrd"
    monkeypatch.setattr(rr, "GrpcSink", lambda url: rr.FileSink(live_path))
    archive_path = tmp_path / "full.rrd"
    output = ControllerRecording(archive_path, tmp_path / "view.rbl", "rerun+http://127.0.0.1:9877/proxy")
    robot = BaxterKinematics()
    scene = {"frame_id": "base", "objects": []}
    trajectory = compile_trajectory([], scene, robot)
    samples = trajectory["samples"]
    try:
        output.begin(trajectory, scene, robot, controller={"message": "test"}, time_s=0.)
        output.write_samples(samples, robot)
        expected = [0]
        for tick in range(1, 101):
            now[0] = tick * 0.04
            output.write_idle(now[0], robot)
            expected.append(round(now[0] * 1e9))
        assert output._window.sent == exporter.LIVE_SAMPLE_WINDOW
        assert len(output._window.pending) == 1
        # Other timeline events and a jump in simulated time give no credit.
        output.note(8000, "new command")
        output.write_idle(8001., robot)
        expected.append(8001_000_000_000)
        progress.acknowledged = output._window.sent
        output.write_idle(8002., robot)
        expected.append(8002_000_000_000)
        start = output._window.sent
        # A healthy viewer sees every subsequent sample.
        for tick in range(1, 21):
            progress.acknowledged = output._window.sent
            now[0] += .04
            time_s = 8002 + tick * .04
            output.write_idle(time_s, robot)
            expected.append(round(time_s * 1e9))
        output.flush()
        assert output._window.sent == start + 20
    finally:
        output.close()

    def clock_frames(path):
        return [chunk.to_record_batch() for chunk in RrdReader(path).stream()
                if chunk.entity_path == "/telemetry/sim/clock" and
                "Scalars:scalars" in chunk.to_record_batch().schema.names]

    def times(frames):
        return sorted(t for frame in frames for t in frame["sim_time"].cast("int64").to_pylist())

    archived = clock_frames(archive_path)
    preview = clock_frames(live_path)
    assert times(archived) == expected
    assert all(exporter.LIVE_ACK_TIMELINE not in f.schema.names for f in archived)
    assert times(preview)[-21:] == expected[-21:]
    assert len(times(preview)) < len(expected)
    assert max(f.num_rows for f in preview) >= 2
    markers = sorted(n for f in preview for n in f[exporter.LIVE_ACK_TIMELINE].to_pylist())
    assert markers == list(range(1, len(markers) + 1))
    assert any(chunk.entity_path == "/events/controller" and
               any("new command" in values for values in chunk.to_record_batch()["TextLog:text"].to_pylist())
               for chunk in RrdReader(live_path).stream())


def test_custom_proxy_and_live_gate_on_oversized_runtime_batches(monkeypatch):
    from motion import rerun_export as exporter

    monkeypatch.setattr(exporter, "monotonic", lambda: 1.)
    batch = [({"time_s": float(i)}, None) for i in range(80)]
    for progress in (None, SimpleNamespace(acknowledged=0)):
        window = exporter._LiveTelemetryWindow(progress)
        frames, gap = window.take(batch)
        if progress is None:
            assert frames == batch and not gap
            assert window.take(batch, force=True) == (batch, False)
        else:
            assert frames == batch[-exporter.LIVE_SAMPLE_WINDOW:] and gap
            assert window.take(batch, force=True) == ([], False)

    def unexpected_monitor(*args):
        pytest.fail("remote proxy shouldn't be polled through viewer control")

    monkeypatch.setattr(exporter, "_ViewerProgress", unexpected_monitor)
    monkeypatch.setattr(exporter, "_ControllerOutput", lambda *args: None)
    custom = ControllerRecording(None, None, "rerun+https://remote.example:9877/proxy")
    assert custom._window.progress is None


def test_explicit_replay_preserves_all_live_samples(tmp_path, monkeypatch):
    import rerun as rr
    from motion import rerun_export as exporter
    from motion.kinematics import BaxterKinematics
    from motion.trajectory import compile_trajectory

    live = tmp_path / "finite.rrd"
    monkeypatch.setattr(rr, "GrpcSink", lambda url: rr.FileSink(live))
    progress = SimpleNamespace(acknowledged=0, close=lambda: None)
    monkeypatch.setattr(exporter, "_ViewerProgress", lambda url, recording_id: progress)
    recording = ControllerRecording(tmp_path / "archive.rrd", tmp_path / "blueprint.rbl",
                                    "rerun+http://127.0.0.1:9877/proxy")
    model = BaxterKinematics()
    scene = {"frame_id": "base", "objects": []}
    trajectory = compile_trajectory([], scene, model)
    initial = trajectory["samples"][0]
    count = 3 * exporter.LIVE_SAMPLE_WINDOW
    trajectory["samples"] = [{**initial, "time_s": i / 25} for i in range(count)]
    try:
        recording.append(trajectory, scene, model, controller={"message": "Replay"})
    finally:
        recording.close()
    times = [t for chunk in RrdReader(live).stream() if chunk.entity_path == "/telemetry/sim/clock"
             for t in chunk.to_record_batch()["sim_time"].cast("int64").to_pylist()]
    assert sorted(times) == [i * 40_000_000 for i in range(count)]


class FakeBaxter:
    def __init__(self):
        self.grippers = []

    def links(self, left_q, right_q, *, grippers):
        self.grippers.append(grippers)
        matrix = np.eye(4)
        matrix[0, 3] = left_q[0]
        return {"left_gripper_tcp": matrix}


def test_hardware_samples_show_measured_robot_and_aligned_targets(tmp_path, monkeypatch):
    import rerun as rr

    archive_path = tmp_path / "hardware.rrd"
    live_path = tmp_path / "live.rrd"
    layout_path = tmp_path / "view.rbl"
    monkeypatch.setattr(rr, "GrpcSink", lambda url: rr.FileSink(live_path))
    output = ControllerRecording(archive_path, layout_path, "rerun+http://recording.invalid:9877/proxy",
                                 show_table=False)
    model = FakeBaxter()
    pose = np.eye(4).tolist()
    planned = {"positions_rad": [0.1] * 7, "velocities_rad_s": [0.] * 7, "gripper_open": 1.}
    initial = {"time_s": 0., "active_arm": "right", "action_index": 0, "action": "reach",
               "phase": "approach", "object_id": None, "target_id": None, "left": planned,
               "right": planned, "locked_joints_rad": {}, "object_poses": {}, "tool_pose": pose,
               "tool_target": pose}
    right_feedback = {"positions_rad": {"left": [0.17] * 7, "right": [0.14] * 7},
                      "target_rad": [0.12] * 7, "feedback_age_s": 0.015, "gripper_open": {"right": 0.8}}
    left_feedback = {"positions_rad": {"left": [0.21] * 7, "right": [0.16] * 7},
                     "target_rad": [0.2] * 7, "feedback_age_s": 0.025}
    samples = [initial, {**initial, "time_s": 0.1, "hardware": right_feedback},
               {**initial, "time_s": 0.2, "active_arm": "left", "hardware": left_feedback}]
    names = {arm: [f"{arm}_{index}" for index in range(7)] for arm in ("left", "right")}
    trajectory = {"frame_id": "base", "active_arm": "right", "joint_names": names, "samples": samples}
    try:
        output.begin(trajectory, {"objects": []}, model, controller={"message": "Hardware test"}, time_s=0.)
        output.write_samples(samples, model)
        output.write_idle(0.3, model)
        output.write_idle(0.4, model)
    finally:
        output.close()
    assert {"left": 1., "right": 0.8} in model.grippers

    def rows(path, entity, column):
        result = {}
        for chunk in RrdReader(path).stream():
            if chunk.entity_path == entity:
                batch = chunk.to_record_batch()
                if column in batch.schema.names:
                    times = batch["sim_time"].cast("int64").to_pylist()
                    result.update(zip(times, batch[column].to_pylist(), strict=True))
        return result

    for path in (archive_path, live_path):
        def scalars(entity):
            return rows(path, f"/telemetry/{entity}", "Scalars:scalars")

        first, second = 100_000_000, 200_000_000
        assert scalars("hardware/right/target") == {first: [0.12] * 7}
        assert scalars("hardware/left/target") == {second: [0.2] * 7}
        assert scalars("hardware/right/measured") == {first: [0.14] * 7, second: [0.16] * 7}
        assert scalars("hardware/left/measured") == {first: [0.17] * 7, second: [0.21] * 7}
        assert scalars("hardware/feedback_age_s") == {first: [0.015], second: [0.025]}
        errors = scalars("hardware/tracking_error_rad")
        assert sorted(errors) == [first, second]
        assert errors[first] == pytest.approx([0.02])
        assert errors[second] == pytest.approx([0.01])
        assert scalars("baxter/right/positions")[first] == [0.1] * 7
        body = rows(path, "/world/robot_transforms", "Transform3D:translation")
        assert body[first][0] == pytest.approx([0.17, 0., 0.])
        assert body[second][0] == pytest.approx([0.21, 0., 0.])
        assert body[400_000_000][0] == pytest.approx([0.21, 0., 0.])

    viewer = Path(sys.executable).with_name("rerun")
    if viewer.exists():
        layout = subprocess.check_output([str(viewer), "rrd", "print", "-vvv", str(layout_path)], text=True)
        for path in ("/telemetry/hardware/left/target", "/telemetry/hardware/right/measured",
                     "/telemetry/hardware/tracking_error_rad"):
            assert path in layout


def test_rerun_writes_columnar_trajectory_and_blueprint(tmp_path):
    names = {arm: [f"{arm}_{index}" for index in range(7)] for arm in ("left", "right")}
    samples = []
    for i in range(3):
        arm_state = {
            "positions_rad": [0.01 * i] * 7,
            "velocities_rad_s": [0.1 * i] * 7,
            "gripper_open": i / 2,
        }
        samples.append({
            "time_s": i * 0.02,
            "action_index": 0,
            "action": "reach",
            "phase": "approach" if i < 2 else "capture",
            "object_id": "bin/1",
            "target_id": None,
            "left": arm_state,
            "right": arm_state,
            "tool_target": np.eye(4).tolist(),
            "tool_pose": np.eye(4).tolist(),
            "object_poses": {"bin/1": np.eye(4).tolist()},
            "locked_joints_rad": {"left_w2": 0.2} if i > 0 else {},
        })
    plan = {
        "frame_id": "base", "active_arm": "left", "joint_names": names, "samples": samples,
        "command_segments": [{"action_index": 0, "command": "Tilt left near the bin."}],
    }
    scene = {"objects": [{"object_id": "bin/1", "tag": "bin", "transform": np.eye(4).tolist()}]}
    model = FakeBaxter()
    recording = tmp_path / "motion.rrd"
    blueprint = tmp_path / "motion.rbl"

    export_rerun(plan, scene, model, recording, blueprint)

    assert model.grippers == [
        {"left": 0.0, "right": 0.0}, {"left": 0.5, "right": 0.5}, {"left": 1.0, "right": 1.0}
    ]
    for artifact in (recording, blueprint):
        assert artifact.read_bytes().startswith(b"RRF2")

    viewer = Path(sys.executable).with_name("rerun")
    if viewer.exists():
        subprocess.run(
            [str(viewer), "rrd", "verify", str(recording), str(blueprint)],
            check=True, capture_output=True,
        )
        result = subprocess.run(
            [str(viewer), "rrd", "print", "-v", str(recording)], check=True, capture_output=True, text=True,
        )
        for label in (
            "/world/bodies/left_gripper_tcp", "/world/objects/bin", "/voxels", "/bounds", "/size_m",
            "/telemetry/baxter/left/positions", "/telemetry/tool/position_error_m", "/events/actions",
            "/events/timeline/01_command", "/events/timeline/02_action", "/events/timeline/03_phase",
        ):
            assert label in result.stdout
        layout = subprocess.run(
            [str(viewer), "rrd", "print", "-v", str(blueprint)],
            check=True, capture_output=True, text=True,
        ).stdout
        assert layout.count("@ScalarAxis:range") == layout.count("@ScalarAxis:zoom_lock") == 9
        assert "@Background:kind" in layout


def test_rerun_exports_controller_snapshot_without_objects(tmp_path):
    from motion.kinematics import BaxterKinematics
    from motion.trajectory import compile_trajectory
    from scipy.spatial.transform import Rotation

    scene = {"frame_id": "base", "objects": []}
    event = {"kind": "run", "revision": 2, "mode": "offline", "status": "unsupported",
             "command": "Play a song.", "message": "Unsupported command.", "plan": {"actions": []}}
    model = BaxterKinematics("right")
    trajectory = compile_trajectory([], scene, model)
    assert len(trajectory["samples"]) == 1
    recording = tmp_path / "scene.rrd"
    blueprint = tmp_path / "scene.rbl"
    export_rerun(trajectory, scene, model, recording, blueprint, controller=event)
    for artifact in (recording, blueprint):
        assert artifact.read_bytes().startswith(b"RRF2")

    sample = trajectory["samples"][0]
    poses = model.links(sample["left"]["positions_rad"], sample["right"]["positions_rad"],
                        grippers={arm: sample[arm]["gripper_open"] for arm in ("left", "right")})
    chunks = [chunk.to_record_batch() for chunk in RrdReader(recording).stream()
              if chunk.entity_path == "/world/robot_transforms"]
    assert len(chunks) == 1
    values = chunks[0].select([name for name in chunks[0].schema.names if name.startswith("Transform3D:")])
    for name, row in zip(poses, values.to_pylist(), strict=True):
        assert row["Transform3D:child_frame"] == [f"tf#/world/bodies/{name}"]
        assert row["Transform3D:parent_frame"] == ["tf#/world/bodies"]
        assert row["Transform3D:translation"][0] == pytest.approx(poses[name][:3, 3], abs=1e-6)
        rotation = Rotation.from_quat(row["Transform3D:quaternion"][0]).as_matrix()
        np.testing.assert_allclose(rotation, poses[name][:3, :3], atol=1e-6)

    viewer = Path(sys.executable).with_name("rerun")
    if viewer.exists():
        for entity, content in (
            ("/metadata/controller", '"kind": "run"'),
            ("/events/controller", event["message"]),
            ("/events/timeline/01_command", event["command"]),
        ):
            result = subprocess.check_output(
                [str(viewer), "rrd", "print", "-vvv", "--entity", entity, str(recording)], text=True,
            )
            assert content in result
        layout = subprocess.check_output([str(viewer), "rrd", "print", "-vvv", str(blueprint)], text=True)
        assert "[Controller]" in layout and "[/metadata/controller]" in layout


def test_live_rerun_keeps_repeated_samples_with_rows_and_columns(tmp_path):
    path = tmp_path / "live.rrd"
    recording = ControllerRecording(path, tmp_path / "live.rbl")
    pose = np.eye(4)
    arm = {"positions_rad": [0.1] * 7, "velocities_rad_s": [0.] * 7, "gripper_open": 1.}
    samples = [{"time_s": time, "left": arm, "right": arm, "tool_pose": pose, "tool_target": pose,
                "action_index": -1, "locked_joints_rad": {}} for time in (0.04, 0.08, 0.12, 0.16)]
    try:
        _sample_batch(recording._stream, samples[:1], [{}], {}, live=True)
        _sample_batch(recording._stream, samples[1:], [{}] * 3, {}, live=True)
        recording.flush()
    finally:
        recording.close()

    paths = {"/telemetry/baxter/right/positions", "/world/tool/achieved", "/telemetry/sim/clock"}
    rows = {}
    for chunk in RrdReader(path).stream():
        if chunk.entity_path in paths:
            batch = chunk.to_record_batch()
            rows.setdefault(chunk.entity_path, []).extend(batch["sim_time"].cast("int64").to_pylist())
    assert {path: sorted(times) for path, times in rows.items()} == {
        path: [40_000_000, 80_000_000, 120_000_000, 160_000_000] for path in paths
    }


def test_rerun_draws_joint_control_and_angles_on_baxter(tmp_path):
    import json

    from motion.kinematics import BaxterKinematics
    from motion.trajectory import compile_trajectory
    from reasoning.__main__ import HERE, plan_request

    scene = json.loads((HERE / "demo_scene.json").read_text())
    model = BaxterKinematics("right")
    plan = plan_request(scene, "Tilt left.", "offline")
    motion = compile_trajectory(plan, scene, model, sample_hz=8)
    path = tmp_path / "tilt.rrd"
    export_rerun(motion, scene, model, path, tmp_path / "tilt.rbl")

    labels = {}
    colors = {}
    for chunk in RrdReader(path).stream():
        if chunk.entity_path.startswith("/world/joints/"):
            batch = chunk.to_record_batch()
            if "Points3D:labels" in batch.schema.names:
                times = batch["sim_time"].cast("int64").to_pylist()
                labels.setdefault(chunk.entity_path, {}).update(zip(times, batch["Points3D:labels"].to_pylist()))
                colors.setdefault(chunk.entity_path, {}).update(zip(times, batch["Points3D:colors"].to_pylist()))
                assert len(batch["Points3D:positions"][0].as_py()) == 7
    assert len(labels["/world/joints/left"]) == len(motion["samples"])
    assert all(label.endswith("· Hold") for label in labels["/world/joints/left"][0])
    tilt = next(sample for sample in motion["samples"] if sample["phase"] == "capture")
    time_ns = round(tilt["time_s"] * 1e9)
    left = labels["/world/joints/left"][time_ns]
    assert left[-1] == f"W2 {tilt['left']['positions_rad'][-1]:+.2f} rad · Recorded"
    assert all(label.endswith("· Recorded") for label in left[-3:])
    assert all(label.endswith("· Hold") for label in left[:-3])
    assert all(label.endswith("· Hold") for label in labels["/world/joints/right"][time_ns])
    left_colors = colors["/world/joints/left"][time_ns]
    assert len(set(left_colors[-3:])) == 1 and left_colors[-1] != left_colors[0]


def test_state_lanes_change_at_command_action_and_phase_boundaries():
    logged = {}

    class Recording:
        def send_columns(self, path, *, indexes, columns, strict):
            times = indexes[0].as_arrow_array().cast("int64").to_pylist()
            values = next(iter(columns)).as_arrow_array().to_pylist()
            logged[path] = [(time, value[0]) for time, value in zip(times, values)]

    def sample(t, index, action, phase, target=None):
        return {"time_s": t, "action_index": index, "action": action, "phase": phase,
                "object_id": "glass" if index >= 0 else None, "target_id": target}

    samples = [
        sample(0, -1, "initial", "home"),
        sample(0.1, 0, "reach", "approach"),
        sample(0.2, 0, "reach", "approach"),
        sample(0.3, 0, "reach", "capture"),
        sample(0.4, 1, "tilt_left", "capture", "bin"),
    ]
    _states(Recording(), samples, [
        {"action_index": 0, "command": "Reach toward the glass."},
        {"action_index": 1, "command": "Tilt left near the bin."},
    ])
    assert logged["events/timeline/01_command"] == [
        (0, "Reach toward the glass."), (400_000_000, "Tilt left near the bin."),
    ]
    assert logged["events/timeline/02_action"] == [
        (0, "Ready"), (100_000_000, "1 Reach"), (400_000_000, "2 Tilt L"),
    ]
    assert logged["events/timeline/03_phase"] == [
        (0, "Home"), (100_000_000, "Prep"), (300_000_000, "Motion"),
    ]
