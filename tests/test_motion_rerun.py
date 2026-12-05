from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("rerun")

from rerun.chunk import RrdReader

from motion.rerun_export import ControllerRecording, _sample_batch, _states, export_rerun


class FakeBaxter:
    def __init__(self):
        self.grippers = []

    def links(self, left_q, right_q, *, grippers):
        self.grippers.append(grippers)
        matrix = np.eye(4)
        matrix[0, 3] = left_q[0]
        return {"left_gripper_tcp": matrix}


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
