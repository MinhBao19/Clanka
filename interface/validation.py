"""Checks for software executability, not physical robot acceptance."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from motion.trajectory import _transform
from motion.kinematics import BaxterKinematics


def pose_error(actual, expected):
    actual = _transform(actual, "observed pose")
    expected = _transform(expected, "intended pose")
    return (
        float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])),
        float(Rotation.from_matrix(actual[:3, :3] @ expected[:3, :3].T).magnitude()),
    )


def check_preconditions(plan, scene):
    """The current compiler cannot transport a support and its contents together."""
    picks = {a["object_id"]: i for i, a in enumerate(plan["actions"]) if a["action"] == "pick_up"}
    for obj in scene["objects"]:
        parent = obj.get("on_target_id") or obj.get("inside_target_id")
        if parent in picks and (obj["object_id"] not in picks or picks[obj["object_id"]] > picks[parent]):
            raise ValueError(f"Cannot move occupied {parent}; move {obj['object_id']} off/out of it first.")


def terminal_scene(plan, scene, sample):
    """Use sampled poses; planner relationships remain explicitly logical state."""
    if sample["held_object_id"] is not None:
        raise ValueError("The compiled command ends with an object still held.")
    base = _transform(scene.get("base_from_frame", np.eye(4)), "base_from_frame")
    inverse = np.linalg.inv(base)
    updated = deepcopy(plan["final_scene"])
    if "base_from_frame" in scene:
        updated["base_from_frame"] = scene["base_from_frame"]
    errors = {}
    if set(sample["object_poses"]) != {obj["object_id"] for obj in updated["objects"]}:
        raise ValueError("Compiled object identities do not match the intended scene.")
    for obj in updated["objects"]:
        observed = inverse @ _transform(sample["object_poses"][obj["object_id"]], obj["object_id"])
        position, rotation = pose_error(observed, obj["transform"])
        errors[obj["object_id"]] = {"position_m": position, "rotation_rad": rotation}
        if position > 1e-6 or rotation > 1e-6:
            raise ValueError(f"Compiled terminal pose of {obj['object_id']} differs from the planned scene.")
        obj["transform"] = observed.tolist()
    return updated, errors


def check_trajectory(plan, scene, trajectory, model):
    """Recompute knot FK and compare timed samples with configured constraints."""
    samples = trajectory["samples"]
    if len(samples) < 2:
        raise ValueError("The compiler did not produce motion for the selected arm.")
    times = np.array([sample["time_s"] for sample in samples])
    if not np.isfinite(times).all() or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Compiled sample times must be finite and strictly increasing from zero.")
    indexes = list(dict.fromkeys(s["action_index"] for s in samples[1:]))
    if indexes != list(range(len(plan["actions"]))):
        raise ValueError("Compiled samples do not cover every planned action in order.")
    for sample in samples:
        for arm in ("left", "right"):
            model._configuration(sample[arm]["positions_rad"], arm)
            opening = sample[arm]["gripper_open"]
            if not np.isfinite(opening) or not 0 <= opening <= 1:
                raise ValueError("Compiled gripper opening is invalid.")
        for pose in sample["object_poses"].values():
            _transform(pose, "sampled object")
    models = {model.arm: model}
    for arm in ("left", "right"):
        if arm not in models:
            models[arm] = BaxterKinematics(arm)
        speeds = np.array([s[arm]["velocities_rad_s"] for s in samples])
        if speeds.shape != (len(samples), 7) or not np.isfinite(speeds).all() or np.any(np.abs(speeds) > models[arm].velocity_limits + 1e-8):
            raise ValueError("Compiled motion violates finite joint velocity limits.")
    knots = trajectory["keyframes"]
    if not knots or knots[-1]["sample_index"] != len(samples) - 1:
        raise ValueError("Compiled motion is missing its terminal keyframe.")
    max_position = max_rotation = 0.
    for knot in knots:
        sample = samples[knot["sample_index"]]
        solver = models[sample["active_arm"]]
        actual = solver.forward(sample[solver.arm]["positions_rad"])
        position, rotation = pose_error(actual, sample["tool_target"])
        max_position, max_rotation = max(position, max_position), max(rotation, max_rotation)
        if position > solver.position_tolerance_m or rotation > solver.rotation_tolerance_rad:
            raise ValueError(f"Compiled keyframe {knot['phase']} fails Baxter FK tolerance.")
    _, errors = terminal_scene(plan, scene, samples[-1])
    return {
        "scope": "kinematic_playback", "compiled_checks_passed": True,
        "playback_completed": False, "expected_samples": len(samples), "consumed_samples": 0,
        "action_count": len(plan["actions"]), "knot_count": len(knots),
        "max_knot_position_error_m": max_position, "max_knot_rotation_error_rad": max_rotation,
        "position_tolerance_m": model.position_tolerance_m,
        "rotation_tolerance_rad": model.rotation_tolerance_rad,
        "terminal_pose_errors": errors,
        "release_corrections": trajectory.get("release_corrections", []),
        "outcome_evidence": "sampled poses; release poses imposed by compiler; relationships logical",
        "unchecked": ["collision", "contact", "grasp stability", "liquid transfer", "acceleration", "jerk", "hardware tracking"],
        "physical_task_validated": False,
    }
