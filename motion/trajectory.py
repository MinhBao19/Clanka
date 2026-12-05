"""Compile object-relative action keyframes into sampled Baxter joint motion."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .kinematics import BaxterKinematics, MotionIKError, SIDES
from .voxels import object_size_m


KEYFRAMES = Path(__file__).with_name("keyframes.json")
ACTIONS = {"pick_up", "move_to", "tilt_wrist", "return_upright", "release", "wave_object", "mix_wrist"}


def _transform(value, label):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)):
        raise ValueError(f"{label} must be a finite homogeneous 4×4 transform")
    basis = matrix[:3, :3]
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5) or np.linalg.det(basis) <= 0:
        raise ValueError(f"{label} must contain a proper rotation")
    return matrix


def _xyz(value, label):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must contain three finite distances")
    return vector


def _scene(scene):
    if not isinstance(scene, dict) or not isinstance(scene.get("objects"), list):
        raise ValueError("scene must contain an objects array")
    frame = scene.get("frame_id")
    if not isinstance(frame, str) or not frame:
        raise ValueError("scene frame_id is required")
    if frame != "base" and "base_from_frame" not in scene:
        raise ValueError("non-base scenes require a base_from_frame transform")
    base = _transform(scene.get("base_from_frame", np.eye(4)), "base_from_frame")
    objects = {}
    for item in scene["objects"]:
        if not isinstance(item, dict):
            raise ValueError("each scene object must be a JSON object")
        object_id, tag = item.get("object_id"), item.get("tag")
        if not isinstance(object_id, str) or not object_id or object_id in objects:
            raise ValueError("scene object IDs must be unique nonempty strings")
        if not isinstance(tag, str) or not tag:
            raise ValueError(f"{object_id} must have a tag")
        objects[object_id] = base @ _transform(item.get("transform"), object_id)
    return base, objects


def _actions(plan):
    if isinstance(plan, dict):
        if plan.get("status", "success") != "success":
            raise ValueError("motion requires a successful action plan")
        plan = plan.get("actions")
    if not isinstance(plan, list):
        raise ValueError("expected an action array or a JSON plan containing actions")
    return plan


def _command_segments(plan, count, command):
    segments = plan.get("command_segments") if isinstance(plan, dict) else None
    if command is not None and segments is not None:
        raise ValueError("--command cannot replace a plan's command_segments")
    if segments is None:
        if command is None and isinstance(plan, dict):
            command = plan.get("command")
        if command is None:
            return []
        segments = [{"action_index": 0, "command": command}]
    if not isinstance(segments, list) or not segments:
        raise ValueError("command_segments must be a nonempty list")
    previous = -1
    cleaned = []
    for segment in segments:
        index = segment.get("action_index") if isinstance(segment, dict) else None
        label = segment.get("command") if isinstance(segment, dict) else None
        if (type(index) is not int or not previous < index < max(count, 1)
                or (not cleaned and index != 0)):
            raise ValueError("command_segments must start at action 0 and have ascending action indexes")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("each command segment needs a nonempty command")
        cleaned.append({"action_index": index, "command": label.strip()})
        previous = index
    return cleaned


def _tool_grasp(profile, arm, tag):
    yaw = profile["grasp_yaw_deg"][arm]
    grasp = np.eye(4)
    grasp[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ np.diag([1, -1, -1])
    grasp[:3, 3] = _xyz(profile["grasp_offset_m"], "grasp_offset_m")
    if tag in profile.get("object_from_tool_by_tag", {}):
        return _transform(profile["object_from_tool_by_tag"][tag], f"{tag} object_from_tool")
    return grasp


def _keyframe_target(keyframe, current, source, destination, grasp):
    offset = _xyz(keyframe.get("offset_m", [0, 0, 0]), "keyframe offset_m")
    reference = keyframe["reference"]
    if reference == "current":
        target = current.copy()
        target[:3, 3] += offset
        return target
    if reference not in {"object", "destination"}:
        raise ValueError(f"unknown keyframe reference {reference!r}")
    anchor = source if reference == "object" else destination
    if anchor is None:
        raise ValueError("this keyframe requires a destination transform")
    target = anchor @ grasp
    target[:3, 3] += anchor[:3, :3] @ offset
    return target


def _joint_locks(keyframe, joint_names, previous, arm):
    locks = {}
    for name, requested in keyframe.get("joints_rad", {}).items():
        full_name = name if name in joint_names else f"{arm}_{name}"
        if full_name not in joint_names or full_name in locks:
            raise ValueError(f"unknown or duplicated keyframe joint {name!r}")
        index = joint_names.index(full_name)
        if requested == "hold":
            requested = float(previous[index])
        elif isinstance(requested, dict):
            delta = requested.get("delta_rad")
            if (set(requested) != {"delta_rad"} or type(delta) not in (int, float)
                    or not math.isfinite(delta)):
                raise ValueError(f"keyframe joint {name!r} needs a finite delta_rad")
            requested = float(previous[index]) + delta
        locks[full_name] = requested
    return locks


def _wrist_sweep(keyframe, model, current, start):
    """Set the wrist angle and derive its reachable tool target with FK."""
    name = f"{model.arm}_w2"
    index = model.joint_names.index(name)
    low, high = model.limits[index]
    offset = keyframe["sweep_rad"]
    if type(offset) not in (int, float) or not 0 <= offset <= (high - low) / 2:
        raise ValueError("sweep_rad must fit within half of the wrist's joint range")
    direction = 1 if start <= (low + high) / 2 else -1
    position = float(start + direction * offset)
    endpoint = current.copy()
    endpoint[index] = position
    return model.forward(endpoint), {name: position}


def _segments(previous, end, start_tool, target, opening, end_opening, ticks, rate):
    delta = end - previous
    rotations = Slerp([0, 1], Rotation.from_matrix([start_tool[:3, :3], target[:3, :3]]))
    for tick in range(1, ticks + 1):
        x = tick / ticks
        fraction = x**3 * (10 + x * (-15 + 6*x))
        derivative = 30*x**2 * (1-x)**2 * rate / ticks
        pose = np.eye(4)
        pose[:3, :3] = rotations(fraction).as_matrix()
        pose[:3, 3] = start_tool[:3, 3] + fraction*(target[:3, 3] - start_tool[:3, 3])
        yield (previous + fraction*delta, derivative*delta, pose,
               opening + fraction*(end_opening - opening))


def compile_trajectory(
    plan, scene, model: BaxterKinematics, *, sample_hz=30, profile=None, command=None,
    initial_positions_rad=None, initial_gripper_open=1.0,
):
    """Plan in the Baxter base frame and return positions and velocities per arm.

    Tool constraints and recorded joint locks are solved at each keyframe.
    Between them a quintic joint interpolation starts and ends at rest.
    """
    if not isinstance(sample_hz, (int, float)) or not math.isfinite(sample_hz) or not 0 < sample_hz <= 250:
        raise ValueError("sample_hz must be in (0, 250]")
    profile = json.loads(KEYFRAMES.read_text()) if profile is None else profile
    base, objects = _scene(scene)
    actions = _actions(plan)
    commands = _command_segments(plan, len(actions), command)
    tags = {item["object_id"]: item["tag"] for item in scene["objects"]}
    sizes = {item["object_id"]: object_size_m(item) for item in scene["objects"]}
    arm = model.arm
    joint_names = model.joint_names_by_arm
    current = (model.start_positions[arm].copy() if initial_positions_rad is None
               else np.asarray(initial_positions_rad, dtype=float))
    if not isinstance(initial_gripper_open, (int, float)) or not 0 <= initial_gripper_open <= 1:
        raise ValueError("initial_gripper_open must be in [0, 1]")
    grip = float(initial_gripper_open)
    held = None
    grasp = None
    tool_from_object = None
    settle_at = None
    samples = []
    knot_rows = []
    release_corrections = []

    def sample(index, action, phase, q, qdot, opening, target_pose, fk, locks):
        arms = {
            side: {
                "positions_rad": (q if side == arm else model.start_positions[side]).tolist(),
                "velocities_rad_s": (qdot if side == arm else np.zeros(7)).tolist(),
                "gripper_open": opening if side == arm else 1.0,
            }
            for side in SIDES
        }
        samples.append({
            "time_s": len(samples) / sample_hz,
            "action_index": index,
            "action": action.get("action", "initial"),
            "phase": phase,
            "object_id": action.get("object_id"),
            "target_id": action.get("target_id"),
            "held_object_id": held,
            **arms,
            "tool_target": target_pose.tolist(),
            "tool_pose": fk.tolist(),
            "object_poses": {key: value.tolist() for key, value in objects.items()},
            "locked_joints_rad": {name: float(q[joint_names[arm].index(name)]) for name in locks},
        })

    initial_pose = model.forward(current)
    initial_phase = "home" if initial_positions_rad is None else "start"
    sample(-1, {}, initial_phase, current, np.zeros(7), grip, initial_pose, initial_pose, {})
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            raise ValueError(f"action {index} must be a JSON object")
        kind, object_id, target_id = (action.get(key) for key in ("action", "object_id", "target_id"))
        if not isinstance(kind, str) or kind not in ACTIONS:
            raise ValueError(f"action {index} is not supported: {kind!r}")
        if not isinstance(object_id, str) or object_id not in objects:
            raise ValueError(f"action {index}: unknown source object {object_id!r}")
        if target_id is not None and (not isinstance(target_id, str) or target_id not in objects):
            raise ValueError(f"action {index}: unknown target object {target_id!r}")
        if kind == "pick_up":
            if held is not None:
                raise ValueError(f"action {index}: already holding {held}")
            grasp = _tool_grasp(profile, arm, tags[object_id])
            settle_at = None
        elif held != object_id:
            raise ValueError(f"action {index}: {kind} requires holding {object_id}")

        source = objects[object_id].copy()
        if "target_transform" in action:
            destination = base @ _transform(action["target_transform"], f"action {index} target_transform")
        else:
            destination = objects.get(target_id)
        if kind == "tilt_wrist" and "target_transform" not in action:
            raise ValueError(f"action {index}: tilt_wrist requires an object target_transform")
        if kind in {"move_to", "tilt_wrist", "return_upright"}:
            settle_at = destination

        keyframes = profile["actions"].get(kind)
        if not keyframes:
            raise ValueError(f"action {index}: no keyframes for {kind}")
        wrist_start = None
        for keyframe in keyframes:
            phase = keyframe["phase"]
            start_tool = model.forward(current)
            if keyframe["reference"] == "wrist":
                if wrist_start is None:
                    wrist_start = current[joint_names[arm].index(f"{arm}_w2")]
                target_pose, locks = _wrist_sweep(keyframe, model, current, wrist_start)
            else:
                target_pose = _keyframe_target(keyframe, start_tool, source, destination, grasp)
                locks = _joint_locks(keyframe, joint_names[arm], current, arm)
            duration = float(keyframe["duration_s"])
            end_grip = float(keyframe.get("gripper_open", grip))
            if not math.isfinite(duration) or duration <= 0 or not 0 <= end_grip <= 1:
                raise ValueError(f"action {index} {phase}: invalid duration or gripper opening")
            try:
                end = model.solve(target_pose, current, locked=locks)
            except MotionIKError as exc:
                raise MotionIKError(f"action {index} {kind}/{phase} ({object_id}): {exc}") from exc

            # The peak derivative of the unit quintic is 1.875.
            velocity_duration = 1.875 * np.max(np.abs(end - current) / model.velocity_limits)
            ticks = math.ceil(max(duration, velocity_duration) * sample_hz)
            for tick, (q, qdot, desired, opening) in enumerate(
                _segments(current, end, start_tool, target_pose, grip, end_grip, ticks, sample_hz), 1
            ):
                fk = model.forward(q)
                if held is not None:
                    objects[held] = fk @ tool_from_object
                if tick == ticks:
                    attachment = keyframe.get("attachment")
                    if attachment == "grasp":
                        held = object_id
                        # Capture the achieved rigid grasp so engaging it does not jump the prop.
                        tool_from_object = np.linalg.inv(fk) @ objects[held]
                        grasp = np.linalg.inv(tool_from_object)
                    elif attachment == "release":
                        released_pose = destination if "target_transform" in action else settle_at
                        if released_pose is not None:
                            release_corrections.append({
                                "sample_index": len(samples), "action_index": index,
                                "object_id": object_id,
                                "before": objects[object_id].tolist(), "after": released_pose.tolist(),
                                "position_m": float(np.linalg.norm(objects[object_id][:3, 3] - released_pose[:3, 3])),
                                "rotation_rad": float(Rotation.from_matrix(
                                    objects[object_id][:3, :3] @ released_pose[:3, :3].T).magnitude()),
                                "policy": "planned_pose_snap",
                            })
                            objects[object_id] = released_pose.copy()
                        held = None
                sample(index, action, phase, q, qdot, opening, desired, fk, locks)
            current, grip = end, end_grip
            knot_rows.append({"sample_index": len(samples) - 1, "action_index": index, "phase": phase})

    return {
        "frame_id": "base",
        "active_arm": arm,
        "joint_names": {side: list(joint_names[side]) for side in SIDES},
        "sample_hz": sample_hz,
        "command_segments": commands,
        "object_sizes_m": {object_id: size for object_id, (size, _) in sizes.items()},
        "object_size_sources": {object_id: source for object_id, (_, source) in sizes.items()},
        "final_held_object_id": held,
        "samples": samples,
        "keyframes": knot_rows,
        "release_corrections": release_corrections,
    }
