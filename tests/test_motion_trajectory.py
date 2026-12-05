import json

import numpy as np
import pytest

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


@pytest.mark.parametrize("kind", ["pick_up", "move_to", "release", "wave_object", "mix_wrist", "tilt_wrist"])
def test_unrecorded_actions_cannot_bypass_the_planner(scene, robot, kind):
    with pytest.raises(ValueError, match="not a captured primitive"):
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


def test_relative_move_rejects_unreachable_or_below_table(scene, robot):
    with pytest.raises(MotionIKError, match="object destination crosses the tabletop"):
        compile_trajectory([_move([0, 0, -.01])], scene, robot)
    for distance in (2., 1e308, 10**400):
        with pytest.raises(MotionIKError, match="move_relative/transport: .*unreachable"):
            compile_trajectory([_move([0, 0, distance])], scene, robot)
