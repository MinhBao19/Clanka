from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("rerun")

from motion.rerun_export import export_rerun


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
            "action": "pick_up",
            "phase": "approach" if i < 2 else "close",
            "object_id": "bin/1",
            "target_id": None,
            "left": arm_state,
            "right": arm_state,
            "tool_target": np.eye(4).tolist(),
            "tool_pose": np.eye(4).tolist(),
            "object_poses": {"bin/1": np.eye(4).tolist()},
            "locked_joints_rad": {"left_w2": 0.2} if i > 0 else {},
        })
    plan = {"frame_id": "base", "active_arm": "left", "joint_names": names, "samples": samples}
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
            [str(viewer), "rrd", "print", str(recording)], check=True, capture_output=True, text=True,
        )
        for label in (
            "/world/bodies/left_gripper_tcp", "/world/objects/bin",
            "/telemetry/baxter/left/positions", "/telemetry/tool/position_error_m", "/events/actions",
        ):
            assert label in result.stdout
