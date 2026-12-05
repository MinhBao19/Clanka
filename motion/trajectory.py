"""Compile captured arm motions and object manipulation profiles into joint trajectories."""

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .keyframes import MotionStep, _transform, manipulation_profiles, manipulation_steps
from .kinematics import BaxterKinematics, MotionIKError, SIDES
from .passive import PRIMITIVES, clips
from .tabletop import TOP_Z, X_LIMITS, Y_LIMITS
from .voxels import object_size_m, voxel_mesh


GRIPPER_YAW_DEG = {"left": 135, "right": 225}
APPROACH_S = 0.6


@dataclass
class _Held:
    object_id: str
    tool_from_object: np.ndarray
    settle_at: np.ndarray | None = None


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


def _anchor(kind, arm, object_pose, size):
    anchor = np.eye(4)
    frame = np.eye(3) if object_pose is None else object_pose[:3, :3]
    anchor[:3, :3] = frame @ Rotation.from_euler("z", GRIPPER_YAW_DEG[arm], degrees=True).as_matrix() @ np.diag([1, -1, -1])
    if object_pose is None:
        anchor[:3, 3] = [0.53, 0.18 if arm == "left" else -0.18, TOP_Z + 0.20]
    else:
        height = size[2] / 2 + (0.018 if kind.startswith("press") else 0.085)
        anchor[:3, 3] = object_pose[:3, 3] + frame @ [0, 0, height]
    return anchor, frame


def _targets(kind, model, recording, anchor, frame):
    times, joint_frames = zip(*recording["frames"])
    low, high = model.limits.T
    # The exported FK frame was unverified. Derive the relative motion using
    # the same calibrated simulation model that will solve its IK targets.
    reference = np.array([model.forward(np.clip(joints, low, high)) for joints in joint_frames])
    reach = kind.startswith("reach")
    press = kind.startswith("press")
    origin = reference[-1] if reach else reference[0]
    translation = reference[:, :3, 3] - origin[:3, 3]
    distance = np.linalg.norm(translation, axis=1)
    rotation = Rotation.from_matrix(origin[:3, :3].T @ reference[:, :3, :3]).as_rotvec()
    offset_cap = 0.10 if reach else 0.035
    angle_cap = 0.25 if reach else 0.85
    translation *= min(1., offset_cap / max(float(distance.max()), 1e-8))
    rotation *= min(1., angle_cap / max(float(np.linalg.norm(rotation, axis=1).max()), 1e-8))

    for index, time in enumerate(times):
        pose = anchor.copy()
        if press:
            # Align the captured out-and-back stroke to the target's surface normal.
            lift = 0.055 * (1 - distance[index] / max(float(distance.max()), 1e-8))
            pose[:3, 3] += frame @ [0, 0, lift]
        else:
            pose[:3, 3] += frame @ translation[index]
            pose[:3, :3] = anchor[:3, :3] @ Rotation.from_rotvec(rotation[index]).as_matrix()
        pose[2, 3] = max(pose[2, 3], TOP_Z + 0.01)
        yield (APPROACH_S if index == 0 else time - times[index - 1]), pose


def _solve_clip(kind, solver, recording, seed, anchor, frame, targeted):
    # Reach and wrist motions can approach from above or at an angle. A
    # simulated press keeps its approach aligned with the surface normal.
    pitches = (0, 35, -35, 60, -60) if targeted and not kind.startswith("press") else (0,)
    for pitch in pitches:
        oriented = anchor.copy()
        rotation = Rotation.from_euler("y", pitch, degrees=True).as_matrix()
        oriented[:3, :3] = frame @ rotation @ frame.T @ anchor[:3, :3]
        solved, previous = [], seed
        try:
            for duration, target in _targets(kind, solver, recording, oriented, frame):
                previous = solver.solve(target, previous)
                solved.append(MotionStep("capture" if solved else "approach", duration, target, previous))
        except MotionIKError as exc:
            failure = exc
            phase = "capture" if solved else "approach"
        else:
            return solved
    raise MotionIKError(f"{kind}/{phase}: {failure}") from failure


def _recorded_wrist(solver, recording, seed):
    times, frames = zip(*recording["frames"])
    wrist = np.asarray(frames)[:, -3:]
    relative = wrist - wrist[0]
    relative *= min(1., 0.8 / max(float(abs(relative).max()), 1e-8))
    low, high = solver.limits[-3:].T
    targets = []
    for index in range(1, len(times)):
        q = seed.copy()
        q[-3:] = np.clip(q[-3:] + relative[index], low, high)
        targets.append(MotionStep("capture", times[index] - times[index - 1], solver.forward(q), q, solver.joint_names[-3:]))
    return targets


def _retarget(kind, solver, recordings, previous, object_pose, size):
    anchor, frame = _anchor(kind, solver.arm, object_pose, size)
    for recording in recordings:
        try:
            solved = _solve_clip(kind, solver, recording, previous, anchor, frame, object_pose is not None)
        except MotionIKError as exc:
            failure = exc
        else:
            return recording, solved
    raise failure


def _base_offset(action, base, solver):
    offset = action.get("offset_m")
    if (not isinstance(offset, (list, tuple)) or len(offset) != 3
            or any(type(value) not in (int, float) or (type(value) is float and not math.isfinite(value))
                   for value in offset)
            or not any(offset)):
        raise ValueError("move_relative requires a nonzero offset_m of three finite distances")
    # The TCP cannot translate farther than twice the length of its kinematic
    # chain. Reject huge requests before converting metres to floating point.
    mj_model = solver.mj_model
    body = mj_model.body(f"{solver.arm}_gripper_tcp").id
    chain_length = 0.
    while body:
        chain_length += np.linalg.norm(mj_model.body_pos[body])
        body = mj_model.body_parentid[body]
    if any(abs(value) > 2 * float(chain_length) for value in offset):
        raise MotionIKError("move_relative/transport: requested displacement is unreachable")
    return base[:3, :3] @ offset


def _object_above_table(center, lower, upper):
    return (center[2] + lower[2] >= TOP_Z - 1e-6
            or center[0] + upper[0] <= X_LIMITS[0] or center[0] + lower[0] >= X_LIMITS[1]
            or center[1] + upper[1] <= Y_LIMITS[0] or center[1] + lower[1] >= Y_LIMITS[1])


def _relative_move(solver, previous, obj, pose, size, offset, already_held):
    vertices, _, _ = voxel_mesh(obj["tag"], size)
    rotated = vertices @ pose[:3, :3].T
    lower, upper = rotated.min(axis=0), rotated.max(axis=0)
    origin = pose[:3, 3]
    if not _object_above_table(origin + offset, lower, upper):
        raise MotionIKError("move_relative/transport: object destination crosses the tabletop")

    if already_held:
        recording, steps, q = None, [], previous
        contact = solver.forward(q)
    else:
        # Retarget a recorded reach to a point above the world-space top of the prop.
        top = np.eye(4)
        top[:3, 3] = origin
        top[2, 3] += upper[2]
        kind = "reach" if solver.arm == "right" else "reach_left"
        recording, steps = _retarget(kind, solver, clips()[kind], previous, top, [0, 0, 0])
        contact = steps[-1].target.copy()
        contact[:3, 3] = top[:3, 3]
        try:
            q = solver.solve(contact, steps[-1].q)
        except MotionIKError as exc:
            raise MotionIKError(f"move_relative/contact: {exc}") from exc
        steps.append(MotionStep("contact", APPROACH_S, contact, q))
        contact = solver.forward(q)
        steps.append(MotionStep("grip", 0.25, contact, q, opening=0., attachment="grasp"))

    end = contact.copy()
    end[:3, 3] += offset
    # Check the end before subdividing a potentially unreachable request.
    distance = math.hypot(*offset)
    try:
        end_q = solver.solve(end, q)
        count = max(1, math.ceil(distance / 0.02))
        for waypoint in range(1, count + 1):
            target = contact.copy()
            target[:3, 3] += (waypoint / count) * offset
            q = end_q if count == 1 else solver.solve(target, q)
            steps.append(MotionStep("transport", distance / (0.12 * count), target, q))
    except MotionIKError as exc:
        raise MotionIKError(f"move_relative/transport: {exc}") from exc
    steps.append(MotionStep("release", 0.25, end, q, opening=1., attachment="release"))
    return recording, steps, contact, (lower, upper)


def _segments(previous, end, start_tool, target, ticks, rate):
    delta = end - previous
    rotations = Slerp([0, 1], Rotation.from_matrix([start_tool[:3, :3], target[:3, :3]]))
    for tick in range(1, ticks + 1):
        x = tick / ticks
        fraction = x**3 * (10 + x * (-15 + 6*x))
        derivative = 30*x**2 * (1-x)**2 * rate / ticks
        pose = np.eye(4)
        pose[:3, :3] = rotations(fraction).as_matrix()
        pose[:3, 3] = start_tool[:3, 3] + fraction*(target[:3, 3] - start_tool[:3, 3])
        yield previous + fraction*delta, derivative*delta, pose, fraction


def compile_trajectory(
    plan, scene, model: BaxterKinematics, *, sample_hz=30, profile=None, command=None,
    initial_positions_rad=None, initial_gripper_open=1.0, joint_speed_limit_rad_s=None,
    check_segment=None,
):
    """Return time-stamped position and velocity vectors for both arms."""
    if not isinstance(sample_hz, (int, float)) or not math.isfinite(sample_hz) or not 0 < sample_hz <= 250:
        raise ValueError("sample_hz must be in (0, 250]")
    velocity_limits = model.velocity_limits
    if joint_speed_limit_rad_s is not None:
        if not math.isfinite(joint_speed_limit_rad_s) or joint_speed_limit_rad_s <= 0:
            raise ValueError("Joint speed limit must be finite and positive")
        velocity_limits = np.minimum(velocity_limits, joint_speed_limit_rad_s)
    profile = json.loads(KEYFRAMES.read_text()) if profile is None else profile
    base, objects = _scene(scene)
    default_profiles = manipulation_profiles()
    manipulation_actions = default_profiles["actions"].keys()
    allowed = manipulation_actions | PRIMITIVES.keys() | {"move_relative"}
    profile = default_profiles if profile is None else profile
    actions = _actions(plan)
    commands = _command_segments(plan, len(actions), command)
    sizes = {item["object_id"]: object_size_m(item) for item in scene["objects"]}
    items = {item["object_id"]: item for item in scene["objects"]}
    poses = {object_id: matrix.tolist() for object_id, matrix in objects.items()}
    joint_names = model.joint_names_by_arm
    models = {model.arm: model}
    current = {arm: q.copy() for arm, q in model.start_positions.items()}
    if isinstance(initial_positions_rad, Mapping):
        if set(initial_positions_rad) != set(SIDES):
            raise ValueError("initial joint positions require both Baxter arms")
        current.update(initial_positions_rad)
    elif initial_positions_rad is not None:
        current[model.arm] = initial_positions_rad
    grip = (dict(initial_gripper_open) if isinstance(initial_gripper_open, Mapping)
            else {arm: initial_gripper_open if arm == model.arm else 1.0 for arm in SIDES})
    if set(grip) != set(SIDES) or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in grip.values()):
        raise ValueError("initial gripper openings must be in [0, 1] for both arms")
    current = {arm: np.asarray(q, dtype=float) for arm, q in current.items()}
    for arm, q in current.items():
        lo, hi = np.asarray(model.mj_model.jnt_range)[[model.mj_model.joint(name).id for name in joint_names[arm]]].T
        if q.shape != (7,) or not np.isfinite(q).all() or np.any(q < lo) or np.any(q > hi):
            raise ValueError(f"invalid initial joint positions for the {arm} arm")

    samples, keyframes = [], []
    stopped = [0.0] * 7
    holds = {}

    def sample(index, action, phase, arm, q, qdot, target_pose, fk, locks=(), mode="ik"):
        held_objects = {side: hold.object_id for side, hold in holds.items()}
        samples.append({
            "time_s": len(samples) / sample_hz,
            "action_index": index,
            "action": action.get("action", "initial"),
            "phase": phase,
            "active_arm": arm,
            "object_id": action.get("object_id"),
            "target_id": action.get("target_id"),
            "held_object_id": held_objects.get(arm, next(iter(held_objects.values()), None)),
            "held_objects": held_objects,
            **{
                side: {
                    "positions_rad": (q if side == arm else current[side]).tolist(),
                    "velocities_rad_s": qdot.tolist() if side == arm else stopped,
                    "gripper_open": grip[side],
                }
                for side in SIDES
            },
            "tool_target": target_pose.tolist(),
            "tool_pose": fk.tolist(),
            "object_poses": poses,
            "locked_joints_rad": {name: float(q[joint_names[arm].index(name)]) for name in locks},
            "control_mode": mode,
        })

    tool = model.forward(current[model.arm])
    sample(-1, {}, "home" if initial_positions_rad is None else "start",
           model.arm, current[model.arm], np.zeros(7), tool, tool)
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            raise ValueError(f"action {index} must be a JSON object")
        kind, object_id = action.get("action"), action.get("object_id")
        if not isinstance(kind, str) or kind not in allowed:
            raise ValueError(f"action {index} is unsupported: {kind!r}")
        if kind not in PRIMITIVES:
            if object_id is None:
                raise ValueError(f"action {index}: {kind} requires a target object")
            holding_arm = next((side for side, hold in holds.items() if hold.object_id == object_id), None)
            arm = action.get("arm", holding_arm or model.arm)
            if arm not in SIDES:
                raise ValueError(f"action {index}: {kind} arm must be left or right")
            if holding_arm is not None and holding_arm != arm:
                raise ValueError(f"action {index}: {object_id} is held by the {holding_arm} arm")
        else:
            arm = PRIMITIVES[kind][0]
        if action.get("arm", arm) != arm:
            raise ValueError(f"action {index}: {kind} uses the {arm} arm")
        if object_id is not None and (not isinstance(object_id, str) or object_id not in objects):
            raise ValueError(f"action {index}: unknown target object {object_id!r}")
        target_id = action.get("target_id")
        if target_id is not None and (not isinstance(target_id, str) or target_id not in objects):
            raise ValueError(f"action {index}: unknown target object {target_id!r}")
        if arm not in models:
            models[arm] = BaxterKinematics(arm)
        solver = models[arm]
        previous = current[arm]
        start_tool = solver.forward(previous)
        object_pose = objects.get(object_id)
        size = sizes[object_id][0] if object_id is not None else None
        hold = holds.get(arm)
        recording = None
        try:
            if kind == "move_relative":
                if hold and hold.object_id != object_id:
                    raise ValueError(f"action {index}: {arm} arm is already holding {hold.object_id}")
                recording, solved, contact, bounds = _relative_move(
                    solver, previous, items[object_id], object_pose, size, _base_offset(action, base, solver),
                    already_held=hold is not None,
                )
            elif kind in manipulation_actions:
                if kind == "pick_up" and hold:
                    raise ValueError(f"action {index}: {arm} arm is already holding {hold.object_id}")
                if kind != "pick_up" and (not hold or hold.object_id != object_id):
                    raise ValueError(f"action {index}: {kind} requires holding {object_id}")
                destination = objects.get(target_id)
                if "target_transform" in action:
                    destination = base @ _transform(action["target_transform"], f"action {index} target_transform")
                elif kind == "tilt_wrist":
                    raise ValueError(f"action {index}: tilt_wrist requires an object target_transform")
                if kind in {"move_to", "tilt_wrist", "return_upright"}:
                    hold.settle_at = destination
                elif kind == "release" and "target_transform" in action:
                    hold.settle_at = destination
                solved = manipulation_steps(
                    profile, action, solver, previous, items[object_id]["tag"], object_pose,
                    destination, hold.tool_from_object if hold else None,
                )
            elif object_pose is None and kind.startswith("tilt"):
                recording = clips()[kind][0]
                solved = _recorded_wrist(solver, recording, previous)
            else:
                target_pose = _keyframe_target(keyframe, start_tool, source, destination, grasp)
                locks = _joint_locks(keyframe, joint_names[arm], current, arm)
            duration = float(keyframe["duration_s"])
            end_grip = float(keyframe.get("gripper_open", grip))
            if not math.isfinite(duration) or duration <= 0 or not 0 <= end_grip <= 1:
                raise ValueError(f"action {index} {phase}: invalid duration or gripper opening")
            try:
                if check_segment is None:
                    end = model.solve(target_pose, current, locked=locks)
                else:
                    end = model.solve(target_pose, current, locked=locks,
                                      accept=lambda candidate: check_segment(current, candidate, grip, end_grip))
            except MotionIKError as exc:
                raise MotionIKError(f"action {index} {kind}/{phase} ({object_id}): {exc}") from exc

            # The peak derivative of the unit quintic is 1.875.
            velocity_duration = 1.875 * np.max(np.abs(end - current) / velocity_limits)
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
                            objects[object_id] = released_pose.copy()
                        held = None
                sample(index, action, phase, q, qdot, opening, desired, fk, locks)
            current, grip = end, end_grip
            knot_rows.append({"sample_index": len(samples) - 1, "action_index": index, "phase": phase})

    return {
        "frame_id": "base",
        "active_arm": samples[1]["active_arm"] if actions else model.arm,
        "joint_names": {arm: list(joint_names[arm]) for arm in SIDES},
        "sample_hz": sample_hz,
        "command_segments": commands,
        "object_sizes_m": {object_id: size for object_id, (size, _) in sizes.items()},
        "object_size_sources": {object_id: source for object_id, (_, source) in sizes.items()},
        "final_held_object_id": samples[-1]["held_object_id"],
        "final_held_objects": samples[-1]["held_objects"],
        "samples": samples,
        "keyframes": keyframes,
    }
