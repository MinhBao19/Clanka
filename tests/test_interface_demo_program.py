import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from interface.demo_program import prepare_demo
from motion.kinematics import BaxterKinematics
from motion.tabletop import TOP_Z, X_LIMITS, Y_LIMITS
from reasoning.__main__ import plan_request
from tools.digital_twin.core import MAX_JOINT_SPEED_RAD_S


@pytest.fixture(scope="module")
def demo():
    model = BaxterKinematics("right")
    scene = json.loads((Path(__file__).resolve().parents[1] / "reasoning" / "demo_scene.json").read_text())
    posture = {
        "left": [.382, -.782, -2.952, .264, -.259, .532, .492],
        "right": [-.084, -.928, -2.117, .1465, -1.216, .576, -.465],
    }
    measured = {name: angle for side, names in model.joint_names_by_arm.items()
                for name, angle in zip(names, posture[side], strict=True)}
    limits = {name: model.mj_model.joint(name).range.tolist() for name in measured}
    return model, scene, {"positions": measured, "limits": limits}


def test_demo_checks_ik_from_both_measured_arms_and_preserves_virtual_grasps(demo):
    model, scene, snapshot = demo
    plan = plan_request(scene, "Wave the glass around in the air.", "offline")
    program = prepare_demo(plan, scene, model, snapshot)
    assert program.targets[0] == snapshot["positions"]
    assert not program.gripper_steps

    samples = program.trajectory["samples"]
    assert {sample["right"]["gripper_open"] for sample in samples} >= {0., 1.}
    assert any(sample["held_object_id"] == "glass_1" for sample in samples)
    assert samples[-1]["held_object_id"] is None
    for target, sample in zip(program.targets, samples, strict=True):
        assert target.keys() == snapshot["positions"].keys()
        for side, names in model.joint_names_by_arm.items():
            assert [target[name] for name in names] == sample[side]["positions_rad"]
            assert np.max(np.abs(sample[side]["velocities_rad_s"])) <= MAX_JOINT_SPEED_RAD_S + 1e-10
    assert all(target["left_s0"] == snapshot["positions"]["left_s0"] for target in program.targets)


def test_demo_routes_a_plan_with_both_arms_and_keeps_table_checks(demo):
    model, scene, snapshot = demo
    mixed = plan_request(scene, "Tilt right, then tilt left", "offline")
    program = prepare_demo(mixed, scene, model, snapshot)
    assert {sample["active_arm"] for sample in program.trajectory["samples"]} == {"left", "right"}
    for side in ("left", "right"):
        assert any(target[f"{side}_w0"] != program.targets[0][f"{side}_w0"] for target in program.targets)

    for sample in program.trajectory["samples"]:
        x, y, z = np.asarray(sample["tool_pose"])[:3, 3]
        if X_LIMITS[0] < x < X_LIMITS[1] and Y_LIMITS[0] < y < Y_LIMITS[1]:
            assert z >= TOP_Z


def test_bottle_grasp_can_reach_the_bin_after_pickup(demo):
    model, scene, snapshot = demo
    scene = deepcopy(scene)
    locations = {"bottle_1": (0.44342, 0.18559, 0.09), "bin_1": (0.52034, -0.16311, 0.1)}
    for obj in scene["objects"]:
        if obj["object_id"] in locations:
            for row, value in zip(obj["transform"][:3], locations[obj["object_id"]], strict=True):
                row[3] = value
    right = [0.3252, -0.6416, 1.3008, 1.2210, -0.8924, 1.5704, -0.1081]
    positions = {**snapshot["positions"], **dict(zip(model.joint_names_by_arm["right"], right, strict=True))}
    plan = plan_request(scene, "Move the bottle into the trash can", "offline")
    program = prepare_demo(plan, scene, model, {**snapshot, "positions": positions})
    last = program.trajectory["samples"][-1]
    assert last["held_object_id"] is None
    np.testing.assert_allclose(np.asarray(last["object_poses"]["bottle_1"])[:3, 3], locations["bin_1"])
