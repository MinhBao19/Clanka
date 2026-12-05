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


def test_directional_move_plays_back_at_the_planned_pose(scene, robot):
    plan = plan_request(scene, "Move the glass 10 cm left.", "offline")
    trajectory = compile_trajectory(plan, scene, robot, sample_hz=12)
    first, last = trajectory["samples"][0], trajectory["samples"][-1]
    start = np.asarray(first["object_poses"]["glass_1"])
    end = np.asarray(last["object_poses"]["glass_1"])
    np.testing.assert_allclose(end[:3, 3] - start[:3, 3], [0, 0.1, 0])
    np.testing.assert_array_equal(end[:3, :3], start[:3, :3])
    assert last["object_poses"]["glass_1"] == plan["final_scene"]["objects"][0]["transform"]
    assert trajectory["final_held_object_id"] is None


@pytest.mark.parametrize("arm", ["right", "left"])
@pytest.mark.parametrize("command, action, object_id", [
    ("Wave the glass around in the air.", "wave_object", "glass_1"),
    ("Spin the wrist to mix the glass.", "mix_wrist", "glass_1"),
])
def test_tabletop_gesture_holds_and_returns_the_object(scene, arm, command, action, object_id):
    model = BaxterKinematics(arm)
    plan = plan_request(scene, command, "offline")
    assert [step["action"] for step in plan["actions"]] == ["pick_up", action, "move_to", "release"]
    assert {step["object_id"] for step in plan["actions"]} == {object_id}
    trajectory = compile_trajectory(plan, scene, model, sample_hz=12)
    samples = trajectory["samples"]
    gesture = [sample for sample in samples if sample["action"] == action]
    assert {sample["held_object_id"] for sample in gesture} == {object_id}
    assert all(sample[arm]["gripper_open"] == 0 for sample in gesture)
    assert samples[0]["object_poses"] == samples[-1]["object_poses"]
    assert trajectory["final_held_object_id"] is None
    if action == "wave_object":
        positions = np.array([sample["tool_pose"] for sample in gesture])[:, :3, 3]
        assert np.ptp(positions[:, 1]) >= 0.09
        assert np.ptp(positions[:, 2]) >= 0.11
    else:
        wrist = f"{arm}_w2"
        angles = [samples[k["sample_index"]]["locked_joints_rad"][wrist]
                  for k in trajectory["keyframes"] if k["phase"] in {"spin", "unwind"}]
        assert len(angles) == 4
        assert angles[:2] == pytest.approx(angles[2:])
        assert abs(angles[0] - angles[1]) == pytest.approx(1.05)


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
