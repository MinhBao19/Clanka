import json
from pathlib import Path

import numpy as np
import pytest

from reasoning.__main__ import plan_request


@pytest.fixture
def demo_scene():
    path = Path(__file__).resolve().parents[1] / "reasoning" / "demo_scene.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("destination", ["bottle", "trash"])
def test_literal_inside_accepts_closed_or_solid_destinations(demo_scene, destination):
    command = f"Put the glass in the {destination}"
    plan = plan_request(demo_scene, command, "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    assert [action["action"] for action in plan["actions"]] == ["pick_up", "move_to", "release"]
    objects = {obj["object_id"]: obj for obj in plan["final_scene"]["objects"]}
    glass, target = objects["glass_1"], objects[f"{destination}_1"]
    assert glass["inside_target_id"] == target["object_id"]
    assert glass["transform"][2][3] == pytest.approx(
        target["transform"][2][3] + (glass["size_m"][2] - target["size_m"][2]) / 2
    )
    assert plan_request(demo_scene, command, "offline")["status"] == "success"


def test_literal_on_open_bin_uses_dimensions_and_xy_offset(demo_scene):
    target = next(obj for obj in demo_scene["objects"] if obj["object_id"] == "bin_1")
    target["placement_offset_m"] = [0.03, -0.02, 0.6]
    plan = plan_request(demo_scene, "Put the glass on the bin", "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    glass = next(obj for obj in plan["final_scene"]["objects"] if obj["object_id"] == "glass_1")
    assert glass["on_target_id"] == "bin_1"
    assert [row[3] for row in glass["transform"][:3]] == pytest.approx([
        target["transform"][0][3] + 0.03,
        target["transform"][1][3] - 0.02,
        target["transform"][2][3] + (target["size_m"][2] + glass["size_m"][2]) / 2,
    ])


def test_group_drop_uses_the_declared_offsets_for_each_item(demo_scene):
    target = next(obj for obj in demo_scene["objects"] if obj["object_id"] == "bin_1")
    target["drop_offset_m"] = [-0.04, 0.01, 0.23]
    target["inside_offset_m"] = [0.02, -0.03, 0.01]
    plan = plan_request(demo_scene, "Put the glass and bottle into the bin", "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    center = np.asarray(target["transform"])[:3, 3]
    for action in plan["actions"]:
        if action["action"] == "move_to":
            assert np.asarray(action["target_transform"])[:3, 3] == pytest.approx(center + [-0.04, 0.01, 0.23])
    for obj in plan["final_scene"]["objects"]:
        if obj["object_id"] in {"glass_1", "bottle_1"}:
            assert obj["inside_target_id"] == "bin_1"
            pose = np.asarray(obj["transform"])[:3, 3]
            assert pose == pytest.approx(center + [0.02, -0.03, 0.01 + (obj["size_m"][2] - target["size_m"][2]) / 2])


def test_planner_keeps_a_saved_literal_relation(demo_scene):
    glass = demo_scene["objects"][0]
    glass["inside_target_id"] = "bottle_1"
    plan = plan_request(demo_scene, "Put the glass in the bottle", "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    assert not plan["actions"]
    saved_glass = next(obj for obj in plan["final_scene"]["objects"] if obj["object_id"] == "glass_1")
    assert saved_glass["inside_target_id"] == "bottle_1"
    assert saved_glass["transform"] == glass["transform"]


def test_dimension_offsets_follow_the_destination_frame(demo_scene):
    base = np.array([[1, 0, 0, 0.1], [0, 0, -1, 0.15], [0, 1, 0, 0.03], [0, 0, 0, 1]])
    demo_scene["frame_id"] = "tilted_frame"
    demo_scene["base_from_frame"] = base.tolist()
    for obj in demo_scene["objects"]:
        obj["transform"] = np.linalg.solve(base, obj["transform"]).tolist()

    plan = plan_request(demo_scene, "Put the glass on the coffee coaster", "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    glass = next(obj for obj in plan["final_scene"]["objects"] if obj["object_id"] == "glass_1")
    pose = base @ glass["transform"]
    assert pose[2, 3] == pytest.approx(0.074)
