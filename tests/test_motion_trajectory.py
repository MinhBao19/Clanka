import json
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motion.keyframes import manipulation_profiles
from motion.kinematics import BaxterKinematics, MotionIKError
from motion.passive import PRIMITIVES, clips
from motion.trajectory import compile_trajectory
from reasoning.__main__ import HERE, plan_request


@pytest.fixture(scope="module")
def scene():
    return json.loads((HERE / "demo_scene.json").read_text())


@pytest.fixture(scope="module")
def robot():
    return BaxterKinematics("right")


def test_catalog_contains_every_imported_episode():
    catalog = clips()
    assert set(catalog) == PRIMITIVES.keys()
    assert {name: len(records) for name, records in catalog.items()} == {
        "reach": 4, "reach_left": 3, "tilt_right": 2, "tilt_left": 2, "press_right": 1,
    }
    for records in catalog.values():
        for clip in records:
            times, positions = zip(*clip["frames"])
            assert times == pytest.approx(np.arange(0, 2.01, 0.25))
            assert np.asarray(positions).shape == (9, 7)
            assert np.isfinite(positions).all()


@pytest.mark.parametrize(("command", "kind"), [
    ("Reach toward the glass", "reach"), ("Reach left toward the bottle", "reach_left"),
    ("Tilt right", "tilt_right"), ("Tilt left", "tilt_left"),
    ("Press right on the coffee coaster", "press_right"),
])
def test_captured_primitives_compile_with_velocity_and_joint_limits(scene, robot, command, kind):
    plan = plan_request(scene, command, "offline")
    motion = compile_trajectory(plan, scene, robot, sample_hz=20)
    samples = motion["samples"]
    arm = PRIMITIVES[kind][0]
    active = BaxterKinematics(arm)
    other = "left" if arm == "right" else "right"
    assert len(samples) > 21
    assert {s["action"] for s in samples[1:]} == {kind}
    assert {s["active_arm"] for s in samples[1:]} == {arm}
    assert {k["episode_id"] for k in motion["keyframes"]} == {clips()[kind][0]["episode_id"]}
    q = np.array([sample[arm]["positions_rad"] for sample in samples])
    qdot = np.array([sample[arm]["velocities_rad_s"] for sample in samples])
    assert np.ptp(q, axis=0).max() > 0.05
    assert np.all((active.limits[:, 0] <= q) & (q <= active.limits[:, 1]))
    assert np.all(abs(qdot) <= active.velocity_limits + 1e-9)
    for s in samples:
        assert s["object_poses"] == samples[0]["object_poses"]
        assert s["held_object_id"] is None
        assert s[arm]["gripper_open"] == s[other]["gripper_open"] == 1
        assert s[other]["positions_rad"] == samples[0][other]["positions_rad"]
    for keyframe in motion["keyframes"]:
        sample = samples[keyframe["sample_index"]]
        assert np.linalg.norm(np.array(sample["tool_pose"])[:3, 3] - np.array(sample["tool_target"])[:3, 3]) < 0.004


def test_motion_retargets_a_relocated_object_using_the_scene_pose(scene, robot):
    command = "Reach toward the glass"
    original = compile_trajectory(plan_request(scene, command, "offline"), scene, robot)
    relocated = json.loads(json.dumps(scene))
    glass = next(obj for obj in relocated["objects"] if obj["object_id"] == "glass_1")
    glass["transform"][0][3] += 0.07
    glass["transform"][1][3] += 0.04
    changed = compile_trajectory(plan_request(relocated, command, "offline"), relocated, robot)
    old_tcp = np.asarray(original["samples"][-1]["tool_pose"])[:3, 3]
    new_tcp = np.asarray(changed["samples"][-1]["tool_pose"])[:3, 3]
    assert new_tcp - old_tcp == pytest.approx([0.07, 0.04, 0], abs=0.005)


def test_switching_arms_keeps_previous_pose(scene, robot):
    command = "Reach toward the glass, then tilt left"
    motion = compile_trajectory(plan_request(scene, command, "offline"), scene, robot)
    samples = motion["samples"]
    first = next(i for i, s in enumerate(samples) if s["action_index"] == 1)
    assert all(s["right"]["positions_rad"] == samples[first - 1]["right"]["positions_rad"] for s in samples[first:])
    assert all(set(s["locked_joints_rad"]) == {"left_w0", "left_w1", "left_w2"} for s in samples[first:])
    assert all(s["left"]["positions_rad"][:4] == samples[0]["left"]["positions_rad"][:4] for s in samples)


@pytest.mark.parametrize("kind", ["teleport", "unrecognized_action"])
def test_unknown_actions_cannot_bypass_the_planner(scene, robot, kind):
    with pytest.raises(ValueError, match="unsupported"):
        compile_trajectory([{"action": kind, "object_id": "glass_1"}], scene, robot)


def test_unreachable_tool_pose_reports_action_and_phase(robot):
    pose = np.eye(4)
    pose[0, 3] = 10
    scene = {"frame_id": "base", "objects": [{"object_id": "far", "tag": "glass", "transform": pose.tolist()}]}
    with pytest.raises(MotionIKError, match=r"action 0 reach/approach: .*unreachable"):
        compile_trajectory([{"action": "reach", "object_id": "far"}], scene, robot)


def _move(offset, arm="right", object_id="glass_1"):
    return {"action": "move_relative", "arm": arm, "object_id": object_id, "offset_m": offset}


def test_relative_moves_chain_in_scene_axes_and_preserve_orientation(scene, robot):
    # A quarter turn about Z makes the scene's left direction Baxter's -X.
    framed = json.loads(json.dumps(scene))
    base_from_frame = np.array([[0., -1, 0, 0.31], [1, 0, 0, -0.11], [0, 0, 1, .02], [0, 0, 0, 1]])
    framed.update(frame_id="camera", base_from_frame=base_from_frame.tolist())
    for obj in framed["objects"]:
        obj["transform"] = np.linalg.solve(base_from_frame, obj["transform"]).tolist()
    glass = np.asarray(framed["objects"][0]["transform"])
    glass[:3, :3] = np.eye(3)
    framed["objects"][0]["transform"] = glass.tolist()
    plan = [_move([0, .025, 0]), _move([0, -.025, 0]), _move([0, 0, .04]), _move([0, 0, -.04])]
    motion = compile_trajectory(plan, framed, robot)
    samples = motion["samples"]
    initial = np.array(samples[0]["object_poses"]["glass_1"])
    position = initial[:3, 3].copy()
    for index, action in enumerate(plan):
        block = [s for s in samples if s["action_index"] == index]
        carry = [s for s in block if s["phase"] == "transport"]
        offset = base_from_frame[:3, :3] @ action["offset_m"]
        end = np.array(block[-1]["object_poses"]["glass_1"])
        assert end[:3, 3] == pytest.approx(position + offset)
        points = np.array([s["object_poses"]["glass_1"] for s in carry])[:, :3, 3]
        tool = np.array([s["tool_pose"] for s in carry])[:, :3, 3]
        assert np.max(np.linalg.norm((tool - points) - (tool - points)[0], axis=1)) < .004
        assert np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) < .015
        assert {s["held_object_id"] for s in carry} == {"glass_1"}
        assert all(s["right"]["gripper_open"] == 0 for s in carry)
        assert block[-1]["held_object_id"] is None
        assert block[-1]["right"]["gripper_open"] == 1
        for s in block:
            assert np.asarray(s["object_poses"]["glass_1"])[:3, :3] == pytest.approx(initial[:3, :3])
            assert s["left"]["positions_rad"] == samples[0]["left"]["positions_rad"]
            assert s["object_poses"]["can_1"] == samples[0]["object_poses"]["can_1"]
        position = end[:3, 3]
    assert position == pytest.approx(initial[:3, 3])
    for frame in motion["keyframes"]:
        assert ("episode_id" in frame) == (frame["phase"] in {"approach", "capture"})


def test_relative_move_from_other_arm_updates_subsequent_target(scene, robot):
    motion = compile_trajectory([
        _move([0, -0.03, 0.02], arm="left", object_id="can_1"),
        {"action": "reach_left", "object_id": "can_1"},
    ], scene, robot)
    start, end = motion["samples"][0], motion["samples"][-1]
    assert end["active_arm"] == "left"
    assert end["right"] == start["right"]
    can = np.array(end["object_poses"]["can_1"])
    assert can[:3, 3] - np.array(start["object_poses"]["can_1"])[:3, 3] == pytest.approx([0, -.03, .02])
    assert np.array(end["tool_pose"])[:3, 3] == pytest.approx(can[:3, 3] + [0, 0, .12 / 2 + .085], abs=.004)


@pytest.mark.parametrize("offset", [None, [0, 0, 0], [1, 2], ["2", 0, 0], [False, 0.02, 0], [np.nan, 0, 0]])
def test_relative_move_rejects_invalid_offsets(scene, robot, offset):
    with pytest.raises(ValueError, match="offset_m"):
        compile_trajectory([_move(offset)], scene, robot)


def test_relative_move_rejects_unreachable_distance(scene, robot):
    for distance in (2., 1e308, 10**400):
        with pytest.raises(MotionIKError, match="move_relative/transport: .*unreachable"):
            compile_trajectory([_move([0, 0, distance])], scene, robot)


def test_relative_move_below_table_is_allowed_for_virtual_props(scene, robot):
    move = [_move([0, 0, -.01])]
    samples = compile_trajectory(move, scene, robot)["samples"]
    start, end = (sample["object_poses"]["glass_1"][2][3] for sample in (samples[0], samples[-1]))
    assert end == pytest.approx(start - 0.01)
    with pytest.raises(MotionIKError, match="object destination crosses the tabletop"):
        compile_trajectory(move, scene, robot, check_segment=lambda *_: True)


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


def test_dual_arm_grasps_survive_captured_motion_and_release_independently(scene, robot):
    steps = [
        {"action": "pick_up", "arm": "right", "object_id": "glass_1"},
        {"action": "pick_up", "arm": "left", "object_id": "can_1"},
        {"action": "tilt_left", "arm": "left", "object_id": None},
        {"action": "release", "object_id": "can_1"},
        _move([0, 0, .02]),
    ]
    samples = compile_trajectory(steps, scene, robot, sample_hz=12)["samples"]
    last_grasp = next(s for s in reversed(samples) if s["action_index"] == 1)
    reference = np.linalg.solve(last_grasp["tool_pose"], last_grasp["object_poses"]["can_1"])
    for row in (s for s in samples if s["action_index"] == 2):
        assert row["held_objects"] == {"left": "can_1", "right": "glass_1"}
        assert row["object_poses"]["glass_1"] == last_grasp["object_poses"]["glass_1"]
        np.testing.assert_allclose(np.linalg.solve(row["tool_pose"], row["object_poses"]["can_1"]), reference, atol=1e-9)
    last_release = next(s for s in reversed(samples) if s["action_index"] == 3)
    assert last_release["held_objects"] == {"right": "glass_1"}
    assert {s["phase"] for s in samples if s["action_index"] == 4} == {"transport", "release"}
    assert samples[-1]["held_objects"] == {}
    assert samples[-1]["held_object_id"] is None


def test_custom_keyframe_profile_preserves_joint_locks_and_capture_provenance(scene, robot):
    profile = deepcopy(manipulation_profiles())
    profile["actions"]["mix_wrist"] = [
        {"phase": "test_sweep", "reference": "wrist", "sweep_rad": .3, "duration_s": .4},
    ]
    plan = plan_request(scene, "Mix the glass", "offline")
    trajectory = compile_trajectory(plan, scene, robot, profile=profile)
    keys = trajectory["keyframes"]
    assert all("episode_id" not in k for k in keys)
    row = next(trajectory["samples"][k["sample_index"]] for k in keys if k["phase"] == "test_sweep")
    assert row["control_mode"] == "keyframe"
    assert set(row["locked_joints_rad"]) == {"right_w2"}
