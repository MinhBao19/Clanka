import json

import pytest

from reasoning.__main__ import HERE, plan_request
from reasoning.offline import offline_choose
from reasoning.planner import plan


POUR = ["pick_up", "move_to", "tilt_wrist", "return_upright", "move_to", "release"]


@pytest.mark.parametrize(("command", "sources", "target", "sequence"), [
    ("Move the glass to the coffee coaster.", {"glass_1"}, "coaster_1",
     ["pick_up", "move_to", "release"]),
    ("Pour the bottle into the glass.", {"bottle_1"}, "glass_1", POUR),
    ("Pour the can into the glass.", {"can_1"}, "glass_1", POUR),
    ("Pour the bottle and can into the glass.", {"bottle_1", "can_1"}, "glass_1", POUR * 2),
    ("Pour the can onto the coffee coaster.", {"can_1"}, "coaster_1", POUR),
    ("Drop the trash into the bin.", {"trash_1"}, "bin_1", ["pick_up", "move_to", "release"]),
    ("Put the glass into the bin.", {"glass_1"}, "bin_1", ["pick_up", "move_to", "release"]),
    ("Move the glass and bottle and trash into the bin.", {"glass_1", "bottle_1", "trash_1"}, "bin_1",
     ["pick_up", "move_to", "release"] * 3),
    ("Move the glass, bottle, and trash onto the coffee coaster.",
     {"glass_1", "bottle_1", "trash_1"}, "coaster_1", ["pick_up", "move_to", "release"] * 3),
    ("Pour the bottle, can, and glass onto the coffee coaster.",
     {"bottle_1", "can_1", "glass_1"}, "coaster_1", POUR * 3),
])
def test_offline_demo_commands_complete(command, sources, target, sequence):
    scene = json.loads((HERE / "demo_scene.json").read_text())
    result = plan_request(scene, command, "offline")

    assert result["status"] == "success", result
    assert result["goal"]["target_id"] == target
    assert {action["object_id"] for action in result["actions"]} == sources
    assert [action["action"] for action in result["actions"]] == sequence
    assert result["final_scene"]["held_object_id"] is None
    before = {obj["object_id"]: obj for obj in scene["objects"]}
    after = {obj["object_id"]: obj for obj in result["final_scene"]["objects"]}
    relation = result["goal"]["relation"]
    for source in sources:
        if relation in {"poured_into", "poured_onto"}:
            assert after[source][f"{relation}_target_id"] == target
            assert after[source]["transform"] == before[source]["transform"]
        elif relation == "inside":
            assert after[source]["inside_target_id"] == target
        else:
            assert after[source]["on_target_id"] == target


def test_multi_object_plan_skips_completed_objects_and_scales_past_old_limit():
    scene = json.loads((HERE / "demo_scene.json").read_text())
    scene["objects"].extend([
        {"object_id": f"item_{i}", "tag": f"item {i}", "transform": scene["objects"][0]["transform"]}
        for i in range(1, 8)
    ])
    source_ids = ["glass_1", *[f"item_{i}" for i in range(1, 8)]]
    scene["objects"][0]["inside_target_id"] = "bin_1"
    command = "Move " + " and ".join(source_ids) + " into bin_1."
    result = plan(scene, command, offline_choose)

    assert result["status"] == "success"
    assert result["goal"]["object_ids"] == source_ids
    assert len(result["actions"]) == 3 * (len(source_ids) - 1)
    assert [step["object_id"] for step in result["actions"] if step["action"] == "pick_up"] == source_ids[1:]


@pytest.mark.parametrize(("command", "expected"), [
    ("Put all other items into the trash bin.", {"glass_1", "coaster_1", "bottle_1", "can_1", "trash_1"}),
    ("Put the rest into the bin.", {"glass_1", "coaster_1", "bottle_1", "can_1", "trash_1"}),
    ("Put all items into the bin except the bottle.", {"glass_1", "coaster_1", "can_1", "trash_1"}),
    ("Move all cans into the bin.", {"can_1"}),
])
def test_bulk_selection_reaches_goal_without_touching_destination(command, expected):
    scene = json.loads((HERE / "demo_scene.json").read_text())
    result = plan_request(scene, command, "offline")
    assert result["status"] == "success", result
    assert len(result["actions"]) == 3 * len(expected)
    assert {step["object_id"] for step in result["actions"]} == expected
    final = {obj["object_id"]: obj["inside_target_id"] for obj in result["final_scene"]["objects"]}
    assert {object_id for object_id, parent in final.items() if parent == "bin_1"} == expected
    assert final["bin_1"] is None
