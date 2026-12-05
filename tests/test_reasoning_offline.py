import json

import pytest

from reasoning.__main__ import HERE, plan_request


SCENE = json.loads((HERE / "demo_scene.json").read_text())


@pytest.mark.parametrize(("command", "kind", "arm", "target"), [
    ("Reach", "reach", "right", None),
    ("Reach toward the glass", "reach", "right", "glass_1"),
    ("Reach with your left arm toward the bottle", "reach_left", "left", "bottle_1"),
    ("Tilt your wrist to the left", "tilt_left", "left", None),
    ("Tilt right near the trash bin", "tilt_right", "right", "bin_1"),
    ("Press the coffee coaster", "press_right", "right", "coaster_1"),
    ("press_right", "press_right", "right", None),
])
def test_offline_grounding(command, kind, arm, target):
    result = plan_request(SCENE, command, "offline")
    assert result["status"] == "success"
    assert result["actions"] == [{"action": kind, "arm": arm, "object_id": target}]


@pytest.mark.parametrize("command", [
    "Pour the bottle into the glass", "Pick up the bottle", "Move the glass onto the coaster",
    "Press left on the coaster", "Wave the bottle around",
])
def test_unrecorded_actions_are_unsupported(command):
    result = plan_request(SCENE, command, "offline")
    assert result["status"] == "unsupported" and result["actions"] == []


def test_offline_grounding_resolves_ordered_targets_and_exclusions():
    ordered = plan_request(SCENE, "Reach toward the bottle and the glass, then tilt left", "offline")
    assert [(step["action"], step["object_id"]) for step in ordered["actions"]] == [
        ("reach", "bottle_1"), ("reach", "glass_1"), ("tilt_left", None),
    ]
    group = plan_request(SCENE, "Reach toward all other objects except the bottle", "offline")
    assert [step["object_id"] for step in group["actions"]] == [
        item["object_id"] for item in SCENE["objects"] if item["object_id"] != "bottle_1"
    ]


@pytest.mark.parametrize(("command", "delta"), [
    ("Move the glass slightly left", [0, 0.05, 0]),
    ("Nudge the glass to the right by 10 mm", [0, -0.01, 0]),
    ("Shift the glass 2 cm up", [0, 0, 0.02]),
    ("Move the glass down a little", [0, 0, -0.05]),
    ("Move the glass by 1 inch towards the front", [0.0254, 0, 0]),
])
def test_offline_relative_action(command, delta):
    result = plan_request(SCENE, command, "offline")
    assert result["actions"] == [{
        "action": "move_relative", "arm": "right", "object_id": "glass_1", "offset_m": delta,
    }]


def test_directional_move_groups_and_explicit_arm():
    result = plan_request(SCENE, "Move the glass and bottle 1 cm up with the left hand", "offline")
    assert result["actions"] == [
        {"action": "move_relative", "arm": "left", "object_id": name, "offset_m": [0, 0, 0.01]}
        for name in ("glass_1", "bottle_1")
    ]
    result = plan_request(SCENE, "Shift everything except the glass 1 cm left", "offline")
    assert [step["object_id"] for step in result["actions"]] == [
        item["object_id"] for item in SCENE["objects"] if item["object_id"] != "glass_1"
    ]


@pytest.mark.parametrize("command", ["Move the glass -2 cm up", "Move the balloon up",
                                     "Move the glass 3 cm up by 2 cm"])
def test_invalid_relative_action_is_atomic(command):
    result = plan_request(SCENE, "Reach toward the glass, then " + command, "offline")
    assert result["status"] == "clarification_required" and result["actions"] == []
