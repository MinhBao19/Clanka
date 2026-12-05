import pytest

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
