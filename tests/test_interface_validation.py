"""Validate the adopted interface, not the superseded standalone simulator."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from interface.validation import check_preconditions, check_trajectory, terminal_scene
from motion.kinematics import BaxterKinematics
from motion.trajectory import compile_trajectory
from reasoning.__main__ import plan_request


SCENE = json.loads(Path("reasoning/demo_scene.json").read_text())


@pytest.fixture(scope="module")
def robot():
    return BaxterKinematics("right")


@pytest.fixture(scope="module")
def placement(robot):
    plan = plan_request(SCENE, "Move the glass to the coffee coaster.", "offline")
    return plan, compile_trajectory(plan, SCENE, robot)


@pytest.mark.parametrize("command", [
    "Pour the bottle and can into the glass.",
    "Move the glass and bottle and trash into the bin.",
    "Wave the bottle around.",
    "Mix the contents of the glass.",
])
def test_complex_commands_have_consistent_compiled_evidence(robot, command):
    plan = plan_request(SCENE, command, "offline")
    check_preconditions(plan, SCENE)
    trajectory = compile_trajectory(plan, SCENE, robot)
    report = check_trajectory(plan, SCENE, trajectory, robot)
    assert report["compiled_checks_passed"]
    assert not report["playback_completed"] and not report["physical_task_validated"]
    assert report["release_corrections"]
    for release in report["release_corrections"]:
        before, after = np.asarray(release["before"]), np.asarray(release["after"])
        assert release["position_m"] == pytest.approx(np.linalg.norm(before[:3, 3] - after[:3, 3]))


@pytest.mark.parametrize("fault, message", [
    ("nonfinite", "finite joint"), ("limit", "joint limits"),
    ("velocity", "velocity limits"), ("time", "strictly increasing"),
    ("missing_action", "every planned action"), ("missing_terminal", "terminal keyframe"),
    ("bad_fk", "FK tolerance"), ("outcome", "terminal pose"),
])
def test_invalid_trajectory_is_not_executable(robot, placement, fault, message):
    plan, original = placement
    trajectory = deepcopy(original)
    if fault == "nonfinite": trajectory["samples"][1]["right"]["positions_rad"][0] = float("nan")
    elif fault == "limit": trajectory["samples"][1]["right"]["positions_rad"][0] = 20
    elif fault == "velocity": trajectory["samples"][1]["right"]["velocities_rad_s"][0] = 100
    elif fault == "time": trajectory["samples"][1]["time_s"] = 0
    elif fault == "missing_action":
        for sample in trajectory["samples"][1:]: sample["action_index"] = 0
    elif fault == "missing_terminal": trajectory["keyframes"].pop()
    elif fault == "bad_fk": trajectory["samples"][trajectory["keyframes"][0]["sample_index"]]["tool_target"][0][3] += 1
    elif fault == "outcome": trajectory["samples"][-1]["object_poses"]["glass_1"][0][3] += .1
    with pytest.raises(ValueError, match=message):
        check_trajectory(plan, SCENE, trajectory, robot)


def test_occupied_support_is_rejected(placement):
    scene = placement[0]["final_scene"]
    plan = plan_request(scene, "Put the coffee coaster into the bin.", "offline")
    with pytest.raises(ValueError, match="occupied"):
        check_preconditions(plan, scene)


def test_terminal_scene_uses_sampled_poses_without_mutating_plan(placement):
    plan, trajectory = placement
    original = deepcopy(plan)
    scene, errors = terminal_scene(plan, SCENE, trajectory["samples"][-1])
    assert plan == original
    assert scene["objects"][0]["transform"] == trajectory["samples"][-1]["object_poses"]["glass_1"]
    assert max(v["position_m"] for v in errors.values()) < 1e-6
