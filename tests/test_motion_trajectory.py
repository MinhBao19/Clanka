import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motion.kinematics import BaxterKinematics, MotionIKError
from motion.trajectory import compile_trajectory
from reasoning.__main__ import HERE, plan_request


@pytest.fixture(scope="module")
def scene():
    return json.loads((HERE / "demo_scene.json").read_text())


@pytest.fixture(scope="module")
def robot():
    return BaxterKinematics("right")


def test_real_baxter_model_compiles_a_pour_with_recorded_wrist_and_ik(scene, robot):
    plan = plan_request(scene, "Pour the can into the glass.", "offline")
    trajectory = compile_trajectory(plan, scene, robot, sample_hz=20)
    samples = trajectory["samples"]
    assert trajectory["command_segments"] == [{"action_index": 0, "command": plan["command"]}]
    assert trajectory["final_held_object_id"] is None
    np.testing.assert_allclose(np.diff([s["time_s"] for s in samples]), 0.05)
    assert list(dict.fromkeys(s["action_index"] for s in samples[1:])) == list(range(len(plan["actions"])))
    angles = np.array([s["right"]["positions_rad"] for s in samples])
    speeds = np.array([s["right"]["velocities_rad_s"] for s in samples])
    assert np.all(angles >= robot.limits[:, 0] - 1e-9)
    assert np.all(angles <= robot.limits[:, 1] + 1e-9)
    assert np.all(np.abs(speeds) <= robot.velocity_limits + 1e-9)
    assert np.allclose([s["left"]["positions_rad"] for s in samples], robot.start_positions["left"])
    assert not np.any([s["left"]["velocities_rad_s"] for s in samples])

    wrist = trajectory["joint_names"]["right"].index("right_w2")
    tilting = [s for s in samples if s["phase"] == "tilt"]
    for row in tilting:
        assert row["locked_joints_rad"]["right_w2"] == row["right"]["positions_rad"][wrist]
    before = next(i for i, s in enumerate(samples) if s["phase"] == "tilt") - 1
    assert tilting[-1]["right"]["positions_rad"][wrist] == pytest.approx(
        samples[before]["right"]["positions_rad"][wrist] - 1.99
    )
    assert not np.allclose(samples[before]["right"]["positions_rad"][:4],
                           tilting[-1]["right"]["positions_rad"][:4])
    assert any(s["right"]["gripper_open"] == 0 for s in samples)
    assert samples[-1]["right"]["gripper_open"] == 1

    for knot in trajectory["keyframes"]:
        sample = samples[knot["sample_index"]]
        target, achieved = map(np.asarray, (sample["tool_target"], sample["tool_pose"]))
        assert np.linalg.norm(target[:3, 3] - achieved[:3, 3]) < robot.position_tolerance_m
        rotation_error = Rotation.from_matrix(target[:3, :3] @ achieved[:3, :3].T).magnitude()
        assert rotation_error < robot.rotation_tolerance_rad


def test_drop_releases_object_at_the_requested_pose(scene, robot):
    action_plan = plan_request(scene, "Put the glass into the bin.", "offline")
    trajectory = compile_trajectory(
        action_plan["actions"], scene, robot, sample_hz=12, command=action_plan["command"],
    )
    end = trajectory["samples"][-1]
    assert end["action"] == "release"
    assert end["object_poses"]["glass_1"] == action_plan["actions"][-1]["target_transform"]
    assert trajectory["final_held_object_id"] is None


def test_prop_pose_matches_scene_grasp_and_planned_placement(scene, robot):
    scene = json.loads(json.dumps(scene))
    scene["objects"][0].update(size_m=[0.081, 0.082, 0.09], size_source="calibrated_model")
    for i, yaw in [(0, 0.1), (1, -0.12)]:
        transform = np.asarray(scene["objects"][i]["transform"])
        transform[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        scene["objects"][i]["transform"] = transform.tolist()
    action_plan = plan_request(scene, "Move the glass to the coffee coaster.", "offline")
    trajectory = compile_trajectory(action_plan, scene, robot, sample_hz=16)
    assert trajectory["object_sizes_m"]["glass_1"] == [0.081, 0.082, 0.09]
    assert trajectory["object_size_sources"]["glass_1"] == "calibrated_model"
    samples = trajectory["samples"]
    source = scene["objects"][0]["transform"]
    assert samples[0]["object_poses"]["glass_1"] == source
    attached = [sample for sample in samples if sample["held_object_id"] == "glass_1"]
    assert attached[0]["object_poses"]["glass_1"] == source
    attachment = np.linalg.inv(attached[0]["tool_pose"]) @ attached[0]["object_poses"]["glass_1"]
    for sample in attached:
        np.testing.assert_allclose(
            np.linalg.inv(sample["tool_pose"]) @ sample["object_poses"]["glass_1"],
            attachment, atol=1e-9,
        )
    planned = next(
        obj for obj in action_plan["final_scene"]["objects"] if obj["object_id"] == "glass_1"
    )
    assert planned["size_m"] == trajectory["object_sizes_m"]["glass_1"]
    assert planned["size_source"] == trajectory["object_size_sources"]["glass_1"]
    assert samples[-1]["object_poses"]["glass_1"] == planned["transform"]
    assert all(row["object_poses"]["coaster_1"] == scene["objects"][1]["transform"] for row in samples)


def test_unreachable_tool_pose_reports_the_action_and_keyframe(robot):
    far = np.eye(4)
    far[0, 3] = 5.0
    scene = {"frame_id": "base", "objects": [
        {"object_id": "far", "tag": "object", "transform": far.tolist()},
    ]}
    with pytest.raises(MotionIKError, match=r"action 0 pick_up/pregrasp .*unreachable"):
        compile_trajectory([{"action": "pick_up", "object_id": "far"}], scene, robot)
