"""Gripper and joint keyframes for the Baxter manipulation profiles."""

from dataclasses import dataclass
from functools import cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import MotionIKError


KEYFRAMES = Path(__file__).with_name("keyframes.json")


@cache
def manipulation_profiles():
    return json.loads(KEYFRAMES.read_text(encoding="utf-8"))


@dataclass
class MotionStep:
    phase: str
    duration: float
    target: np.ndarray
    q: np.ndarray
    locks: tuple = ()
    opening: float | None = None
    attachment: str | None = None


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


def manipulation_steps(profile, action, solver, previous, tag, source, destination, tool_from_object, *,
                       check_segment=None, initial_opening=1.0, allow_pregrasp_detour=False,
                       side_grasp=False):
    kind = action["action"]
    arm = solver.arm
    grasp = (_tool_grasp(profile, arm, tag) if tool_from_object is None
             else np.linalg.inv(tool_from_object))
    keyframes = profile["actions"].get(kind)
    if not keyframes:
        raise ValueError(f"no keyframes for {kind}")

    def solve(seed, orientation, frames=keyframes, target=destination):
        return _manipulation_steps(action, frames, solver, seed, source, target, orientation,
                                   check_segment, initial_opening)

    if side_grasp and kind == "pick_up" and tag == "bottle":
        orientation = grasp.copy()
        pitch = -45 if arm == "left" else 45
        orientation[:3, :3] = Rotation.from_euler("x", pitch, degrees=True).as_matrix() @ grasp[:3, :3]
        return solve(previous, orientation)

    try:
        return solve(previous, grasp)
    except MotionIKError as error:
        if not allow_pregrasp_detour:
            raise
        if kind == "move_to" and tag == "bottle" and action.get("purpose") == "drop":
            # The round virtual bottle can turn about its own upright axis at
            # the destination without changing its drop position or tilt.
            upright = destination.copy()
            heading = -120 if arm == "right" else 120
            upright[:3, :3] = destination[:3, :3] @ Rotation.from_euler("z", heading, degrees=True).as_matrix()
            travel = _xyz(keyframes[0].get("offset_m", [0, 0, 0]), "travel offset_m").copy()
            travel[2] = max(travel[2], 0.08)
            return solve(previous, grasp, [{**keyframes[0], "offset_m": travel}, *keyframes[1:]], upright)
        if kind != "pick_up":
            raise
        failure = error

    home = solver.start_positions[arm]
    raised = home.copy()
    raised[1] -= 0.45
    raised[3] += 0.45
    outboard = raised.copy()
    outboard[0] = -0.55 if arm == "left" else 0.55
    waypoints = [None]
    for waypoint in (home, raised, outboard):
        if check_segment(previous, waypoint, initial_opening, initial_opening):
            waypoints.append(waypoint)

    approaches = [(keyframes, 0, 0)]
    if tag == "bottle":
        # Approach from the outward side when the default pregrasp is too
        # close to the torso. The round virtual grasp also permits a tilt.
        offset = _xyz(keyframes[0].get("offset_m", [0, 0, 0]), "pregrasp offset_m").copy()
        offset[0] = abs(offset[0])
        outward = [{**keyframes[0], "offset_m": offset}, *keyframes[1:]]
        heading = -45 if arm == "right" else 45
        approaches.extend([(outward, 0, 0), (outward, heading, 55)])
        approaches.extend((keyframes, yaw, 0) for yaw in (45, -45, 90, -90, 180))

    for frames, yaw, pitch in approaches:
        oriented = grasp.copy()
        heading = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        tilt = Rotation.from_euler("y", pitch, degrees=True).as_matrix()
        oriented[:3, :3] = heading @ tilt @ grasp[:3, :3]
        for waypoint in waypoints:
            if frames is keyframes and yaw == 0 and waypoint is None:
                continue
            seed = previous if waypoint is None else waypoint
            try:
                steps = solve(seed, oriented, frames)
            except MotionIKError:
                continue
            if waypoint is not None:
                steps.insert(0, MotionStep("pregrasp_clearance", 0.8, solver.forward(waypoint), waypoint))
            return steps
    raise failure


def _manipulation_steps(action, keyframes, solver, previous, source, destination, grasp, check_segment,
                        initial_opening):
    kind = action["action"]
    arm = solver.arm
    wrist_start = None
    steps = []
    grip = initial_opening
    for keyframe in keyframes:
        phase = keyframe["phase"]
        if keyframe["reference"] == "wrist":
            if wrist_start is None:
                wrist_start = previous[solver.joint_names.index(f"{arm}_w2")]
            target, locks = _wrist_sweep(keyframe, solver, previous, wrist_start)
        else:
            target = _keyframe_target(keyframe, solver.forward(previous), source, destination, grasp)
            locks = _joint_locks(keyframe, solver.joint_names, previous, arm)
        duration = float(keyframe["duration_s"])
        opening = keyframe.get("gripper_open")
        if not math.isfinite(duration) or duration <= 0 or (opening is not None and not 0 <= opening <= 1):
            raise ValueError(f"{kind}/{phase}: invalid duration or gripper opening")
        try:
            end_opening = grip if opening is None else opening
            options = {} if check_segment is None else {
                "accept": lambda candidate: check_segment(previous, candidate, grip, end_opening),
            }
            end = solver.solve(target, previous, locked=locks, **options)
        except MotionIKError as exc:
            raise MotionIKError(f"{kind}/{phase} ({action['object_id']}): {exc}") from exc
        attachment = keyframe.get("attachment")
        if attachment == "grasp":
            grasp = np.linalg.solve(source, solver.forward(end))
        steps.append(MotionStep(phase, duration, target, end, tuple(locks), opening, attachment))
        previous = end
        grip = end_opening
    return steps
