import json
from pathlib import Path

import numpy as np
import pytest

from motion.placement import validate_placement
from motion.tabletop import repair_tabletop_scene, validate_tabletop_placement
from reasoning.__main__ import plan_request


@pytest.fixture
def demo_scene():
    path = Path(__file__).resolve().parents[1] / "reasoning" / "demo_scene.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_repair_glass_saved_inside_solid_trash(demo_scene):
    original = {obj["object_id"]: obj for obj in demo_scene["objects"]}
    glass, trash = original["glass_1"], original["trash_1"]
    glass.update(transform=trash["transform"], inside_target_id=trash["object_id"])
    repaired = repair_tabletop_scene(demo_scene)
    for obj in repaired["objects"]:
        validate_tabletop_placement(repaired, obj)
        if obj["object_id"] == "glass_1":
            assert obj["inside_target_id"] is None
            assert obj["transform"][2][3] == pytest.approx(obj["size_m"][2] / 2)
        else:
            assert obj == original[obj["object_id"]]
    assert glass["inside_target_id"] == "trash_1"
    assert repair_tabletop_scene(repaired) == repaired


def test_repair_clears_false_relation_between_separated_props(demo_scene):
    glass = demo_scene["objects"][0]
    glass["inside_target_id"] = "bottle_1"
    repaired = repair_tabletop_scene(demo_scene)
    assert repaired["objects"][0] == {**glass, "inside_target_id": None}
    assert repaired["objects"][1:] == demo_scene["objects"][1:]


@pytest.mark.parametrize("destination", ["bottle", "trash"])
def test_virtual_placement_requires_an_open_container(demo_scene, destination):
    command = f"Put the glass in the {destination}"
    checked = plan_request(demo_scene, command, "offline", tabletop_geometry=True)
    assert checked["status"] == "no_plan"
    assert "no modeled opening" in checked["message"]
    assert not checked["actions"]
    assert plan_request(demo_scene, command, "offline")["status"] == "success"


def test_group_drop_allocates_distinct_bin_slots_and_lands_on_its_floor(demo_scene):
    command = "Put the glass and bottle and can and trash into the bin"
    plan = plan_request(demo_scene, command, "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    scene = plan["final_scene"]
    objects = {obj["object_id"]: obj for obj in scene["objects"]}
    contained = [obj for obj in scene["objects"] if obj["inside_target_id"] == "bin_1"]
    assert len(contained) == 4
    assert len({tuple(row[3] for row in obj["transform"][:2]) for obj in contained}) == 4
    for obj in contained:
        settled_bottom = obj["transform"][2][3] - obj["size_m"][2] / 2
        assert settled_bottom == pytest.approx(0.2 / 12)
        validate_placement(objects, obj["object_id"], "bin_1", "inside")
    for obj in scene["objects"]:
        validate_tabletop_placement(scene, obj)


def test_stack_seats_on_support_and_invalid_compound_is_atomic(demo_scene):
    plan = plan_request(demo_scene, "Put the glass on the coffee coaster", "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    scene = plan["final_scene"]
    glass = next(obj for obj in scene["objects"] if obj["object_id"] == "glass_1")
    assert glass["on_target_id"] == "coaster_1"
    assert glass["transform"][2][3] == pytest.approx(0.024 + 0.10 / 2)
    validate_tabletop_placement(scene, glass)

    compound = "Put the glass in the bin, then put the can in the bottle"
    rejected = plan_request(demo_scene, compound, "offline", tabletop_geometry=True)
    assert rejected["status"] == "no_plan"
    assert not rejected["actions"]


def test_virtual_placements_use_tabletop_axes_in_base_frame(demo_scene):
    base = np.array([[1, 0, 0, 0.1], [0, 0, -1, 0.15], [0, 1, 0, 0.03], [0, 0, 0, 1]])
    demo_scene["frame_id"] = "tilted_frame"
    demo_scene["base_from_frame"] = base.tolist()
    for obj in demo_scene["objects"]:
        obj["transform"] = np.linalg.solve(base, obj["transform"]).tolist()

    plan = plan_request(demo_scene, "Put the glass on the coffee coaster", "offline", tabletop_geometry=True)
    assert plan["status"] == "success"
    scene = plan["final_scene"]
    objects = {obj["object_id"]: obj for obj in scene["objects"]}
    pose = base @ objects["glass_1"]["transform"]
    assert pose[2, 3] == pytest.approx(0.074)
    validate_placement(objects, "glass_1", "coaster_1", "on", base_from_frame=base)
    validate_tabletop_placement(scene, objects["glass_1"])
