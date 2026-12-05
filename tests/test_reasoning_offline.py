import json

import pytest

from reasoning.__main__ import HERE, plan_request

from reasoning.offline import offline_choose


INTENTS = dict.fromkeys(("on", "inside", "poured_into", "poured_onto", "unsupported"), "")


def choose_goal(command, *, extra_can=False):
    objects = [
        ("bottle_1", "bottle", "Water bottle"),
        ("can_1", "can", "Can"),
        ("glass_1", "glass", "Glass"),
        ("trash_1", "trash", "Trash"),
        ("bin_1", "trash_bin", "Waste bin"),
        ("coaster_1", "coffee_coaster", "Coffee coaster"),
        ("shaker_1", "shaker", "Salt and pepper shaker"),
    ]
    if extra_can:
        objects.append(("can_2", "can", "Can"))
    scene = {
        "objects": [
            {"object_id": object_id, "tag": tag, "display_label": label}
            for object_id, tag, label in objects
        ]
    }
    base = {"scene": scene, "command": command}
    intent = offline_choose({**base, "stage": "ground_intent"}, "", INTENTS)
    if intent == "unsupported":
        return intent

    def select(stage, exclude, **extra):
        candidates = {
            f"object_{i}": object_id
            for i, (object_id, _, _) in enumerate(objects)
            if object_id not in exclude
        }
        context = {**base, **extra, "stage": stage, "candidate_objects": candidates}
        key = offline_choose(context, "", dict.fromkeys([*candidates, "clarify"], ""))
        return candidates.get(key)

    target = select("ground_target", ())
    if target is None:
        return "clarify"
    count_options = {f"count_{i}": i for i in range(1, len(objects))}
    count_key = offline_choose(
        {**base, "stage": "ground_source_count", "target_id": target},
        "", dict.fromkeys([*count_options, "all", "group", "clarify"], ""),
    )
    if count_key == "clarify":
        return count_key
    if count_key == "all":
        return intent, tuple(object_id for object_id, _, _ in objects if object_id != target), target
    if count_key == "group":
        sources = []
        for object_id, _, _ in objects:
            if object_id == target:
                continue
            result = offline_choose({
                **base, "stage": "ground_source_member", "target_id": target,
                "candidate_object_id": object_id,
            }, "", {"include": "", "exclude": "", "clarify": ""})
            if result == "clarify":
                return "clarify"
            if result == "include":
                sources.append(object_id)
        return intent, tuple(sources), target

    sources = []
    for i in range(count_options[count_key]):
        source = select(
            "ground_source", [target, *sources], source_index=i,
            target_id=target, selected_source_ids=sources,
        )
        if source is None:
            return "clarify"
        sources.append(source)
    return intent, tuple(sources), target


@pytest.mark.parametrize(("command", "expected"), [
    ("Pour the bottle into the glass.", ("poured_into", ("bottle_1",), "glass_1")),
    ("Please pour from the can into the glass.", ("poured_into", ("can_1",), "glass_1")),
    ("Pour a bottle and can into a glass.", ("poured_into", ("bottle_1", "can_1"), "glass_1")),
    ("Pour both the can and the bottle into the glass.", ("poured_into", ("can_1", "bottle_1"), "glass_1")),
    ("Pour the can onto the coffee coaster.", ("poured_onto", ("can_1",), "coaster_1")),
    ("Pour from can_1 on the coaster.", ("poured_onto", ("can_1",), "coaster_1")),
    ("Pour both the can and bottle on top of the coffee coaster.", ("poured_onto", ("can_1", "bottle_1"), "coaster_1")),
    ("Drop trash into a bin.", ("inside", ("trash_1",), "bin_1")),
    ("Throw the rubbish into the trash can.", ("inside", ("trash_1",), "bin_1")),
    ("Dispose of garbage in a garbage can.", ("inside", ("trash_1",), "bin_1")),
    ("Put away the trash in the waste bin.", ("inside", ("trash_1",), "bin_1")),
    ("Put the glass into the bin.", ("inside", ("glass_1",), "bin_1")),
    ("Place the glass inside the waste bin.", ("inside", ("glass_1",), "bin_1")),
    ("Move the glass to the coffee coaster.", ("on", ("glass_1",), "coaster_1")),
    ("Pour the can onto the saucer.", "clarify"),
    ("Spin the can.", "unsupported"),
    ("Pour the can and bottle and mug into the glass.", "clarify"),
    ("Pour the can and bottle and trash into the glass.", ("poured_into", ("can_1", "bottle_1", "trash_1"), "glass_1")),
    ("Pour the can, bottle, and glass onto the coaster.", ("poured_onto", ("can_1", "bottle_1", "glass_1"), "coaster_1")),
    ("Put the glass, can and bottle into the bin.", ("inside", ("glass_1", "can_1", "bottle_1"), "bin_1")),
    ("Move the bottle and glass to the coffee coaster.", ("on", ("bottle_1", "glass_1"), "coaster_1")),
    ("Put the salt and pepper shaker onto the coaster.", ("on", ("shaker_1",), "coaster_1")),
])
def test_offline_grounding(command, expected):
    assert choose_goal(command) == expected


def test_offline_grounding_reports_ambiguous_sources():
    assert choose_goal("Pour the can into the glass.", extra_can=True) == "clarify"
    assert choose_goal("Pour can_2 into the glass.", extra_can=True) == ("poured_into", ("can_2",), "glass_1")


@pytest.mark.parametrize("source", ["everything", "all objects", "all other items", "every object"])
def test_offline_grounding_all_objects_excludes_destination(source):
    assert choose_goal(f"Put {source} in the bin.") == (
        "inside", ("bottle_1", "can_1", "glass_1", "trash_1", "coaster_1", "shaker_1"), "bin_1",
    )


def test_offline_grounding_resolves_groups_and_exclusions():
    assert choose_goal("Pour all cans onto the coaster.", extra_can=True) == (
        "poured_onto", ("can_1", "can_2"), "coaster_1",
    )
    assert choose_goal("Move all glasses to the coaster.") == ("on", ("glass_1",), "coaster_1")
    assert choose_goal("Drop everything except the bottle and trash into the bin.") == (
        "inside", ("can_1", "glass_1", "coaster_1", "shaker_1"), "bin_1",
    )
    assert choose_goal("Drop all items but the bottle into the bin.") == (
        "inside", ("can_1", "glass_1", "trash_1", "coaster_1", "shaker_1"), "bin_1",
    )
    assert choose_goal("Pour all cans except can_2 onto the coaster.", extra_can=True) == (
        "poured_onto", ("can_1",), "coaster_1",
    )
    assert choose_goal("Drop all items but the mug into the bin.") == "clarify"
    assert choose_goal("Drop everything except the can into the bin.", extra_can=True) == "clarify"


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
def test_captured_offline_grounding(command, kind, arm, target):
    result = plan_request(SCENE, command, "offline")
    assert result["status"] == "success"
    assert result["actions"] == [{"action": kind, "arm": arm, "object_id": target}]


@pytest.mark.parametrize("command", [
    "Pick up the bottle", "Press left on the coaster", "Walk forward",
])
def test_unknown_tasks_are_unsupported(command):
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
