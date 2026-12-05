import copy
import json

import pytest

from motion.passive import PRIMITIVES
from reasoning.__main__ import HERE
from reasoning.offline import offline_choose
from reasoning.planner import DecisionError, plan, validate_scene


def transform(x, y, z):
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


@pytest.fixture
def scene():
    return {
        "frame_id": "base",
        "objects": [
            {"object_id": "glass_1", "tag": "glass", "transform": transform(0.1, 0.2, 0)},
            {
                "object_id": "coaster_1",
                "tag": "coffee_coaster",
                "transform": [[0, -1, 0, 0.4], [1, 0, 0, 0.15], [0, 0, 1, 0], [0, 0, 0, 1]],
                "placement_offset_m": 0.005,
            },
        ],
    }


def test_picks_moves_and_releases_at_rotated_support(scene):
    original = copy.deepcopy(scene)
    result = plan(scene, "move the glass to the coffee coaster", offline_choose)

    assert scene == original
    assert result["status"] == "success"
    assert [step["action"] for step in result["actions"]] == ["pick_up", "move_to", "release"]
    placement = result["actions"][1]["target_transform"]
    assert placement == [[0, -1, 0, 0.4], [1, 0, 0, 0.15], [0, 0, 1, 0.005], [0, 0, 0, 1]]
    final = result["final_scene"]
    assert final["held_object_id"] is None
    assert final["objects"][0]["on_target_id"] == "coaster_1"
    assert final["objects"][0]["transform"] == placement


def test_places_on_existing_target_without_target_type_gate(scene):
    target = scene["objects"][1]
    target["tag"] = "fabric swatch"
    scene["objects"].append(
        {"object_id": "mug_1", "tag": "mug", "transform": transform(0.4, 0.15, 0),
         "on_target_id": "coaster_1"},
    )
    result = plan(scene, "put glass_1 onto the fabric swatch", offline_choose)

    assert result["status"] == "success"
    assert [step["action"] for step in result["actions"]] == ["pick_up", "move_to", "release"]
    placements = {obj["object_id"]: obj["on_target_id"] for obj in result["final_scene"]["objects"]}
    assert placements["glass_1"] == placements["mug_1"] == "coaster_1"


@pytest.mark.parametrize("command, offset, sources", [
    ("Move the glass 10 cm left.", [0, 0.10, 0], ["glass_1"]),
    ("Move the glass to the right by 2 inches.", [0, -0.0508, 0], ["glass_1"]),
    ("Nudge the coaster forward.", [0.05, 0, 0], ["coaster_1"]),
    ("Shift the coaster 20 mm up.", [0, 0, 0.020], ["coaster_1"]),
    ("Move the glass and coaster 10 cm back-left.", [-0.1 / 2**0.5, 0.1 / 2**0.5, 0],
     ["glass_1", "coaster_1"]),
    ("Move all items except the coaster slightly left.", [0, 0.05, 0], ["glass_1"]),
])
def test_directional_moves_keep_rotation_and_use_each_objects_start(scene, command, offset, sources):
    scene["objects"][0]["on_target_id"] = "coaster_1"
    original = copy.deepcopy(scene)
    result = plan(scene, command, offline_choose)
    assert result["status"] == "success", result
    assert scene == original
    assert result["goal"]["offset_m"] == pytest.approx(offset)
    assert "target_id" not in result["goal"]
    moves = result["actions"]
    assert all(a["action"] == "move_relative" for a in moves)
    assert [a["object_id"] for a in moves] == sources
    starts = {obj["object_id"]: obj["transform"] for obj in scene["objects"]}
    ends = {obj["object_id"]: obj for obj in result["final_scene"]["objects"]}
    for move in moves:
        source = move["object_id"]
        start = starts[source]
        target = ends[source]["transform"]
        assert move["offset_m"] == pytest.approx(offset)
        assert [row[:3] for row in start] == [row[:3] for row in target]
        assert [row[3] for row in target[:3]] == pytest.approx([row[3] + d for row, d in zip(start, offset)])
    assert ends["glass_1"]["on_target_id"] is None


@pytest.mark.parametrize("command", ["Move the glass -10 cm left", "Move the glass 5 cm left by 10 cm"])
def test_directional_moves_reject_invalid_distances(scene, command):
    result = plan(scene, command, offline_choose)
    assert result["status"] == "clarification_required"
    assert result["actions"] == []


def test_respects_unsupported_intent(scene):
    result = plan(scene, "play a song", offline_choose)
    assert result["status"] == "unsupported"
    assert result["actions"] == []


def test_rejects_hallucinated_id(scene):
    with pytest.raises(DecisionError, match="not offered"):
        plan(scene, "move the glass", lambda *args: "imaginary_option")


def test_does_not_return_partial_plan_at_step_limit(scene):
    result = plan(
        scene, "move the glass to the coaster",
        offline_choose, max_steps=1,
    )
    assert result["status"] == "no_plan"
    assert result["actions"] == []
    assert "final_scene" not in result


def test_rejects_invalid_rotation_before_consulting_model(scene):
    scene["objects"][0]["transform"][0][0] = -1
    with pytest.raises(ValueError, match="finite rigid"):
        plan(scene, "move the glass", lambda *_: pytest.fail("unexpected model call"))


def test_offline_chooser_handles_ambiguity_and_explicit_id(scene):
    scene["objects"].insert(
        0, {"object_id": "glass_2", "tag": "glass", "transform": transform(0.3, 0.2, 0)}
    )
    scene["objects"].insert(
        1, {"object_id": "tray_1", "tag": "tray", "transform": transform(0.2, 0.1, 0)}
    )
    ambiguous = plan(scene, "move the glass to the coaster", offline_choose)
    assert ambiguous["status"] == "clarification_required"

    result = plan(scene, "move glass_1 to the coaster", offline_choose)
    assert result["status"] == "success"
    assert all(step["object_id"] == "glass_1" for step in result["actions"])
    assert result["actions"][1]["target_id"] == "coaster_1"


def choose_goal_and_next(goal):
    sources = goal.get("object_ids") or [goal["object_id"]]

    def choose(context, question, options):
        stage = context["stage"]
        if stage == "ground_intent":
            return goal["relation"]
        if stage == "ground_source_count":
            return f"count_{len(sources)}"
        if stage == "ground_target":
            desired = goal["target_id"]
        elif stage == "ground_source":
            desired = sources[context["source_index"]]
        else:
            return next(iter(context["candidate_actions"]))
        return next(key for key, object_id in context["candidate_objects"].items()
                    if object_id == desired)
    return choose


@pytest.mark.parametrize("source_ids", [
    ["bottle_1"],
    ["can_1"],
    ["bottle_1", "can_1"],
])
def test_pours_and_returns_each_named_source(scene, source_ids):
    scene["objects"][0]["pour_offset_m"] = [0.01, 0.02, 0.20]
    scene["objects"].extend([
        {"object_id": "bottle_1", "tag": "water_bottle", "transform": transform(0.4, 0.15, 0.09),
         "on_target_id": "coaster_1"},
        {"object_id": "can_1", "tag": "red_bull_can", "transform": transform(0.3, 0.22, 0.055)},
    ])
    subject = {"object_ids": source_ids} if len(source_ids) > 1 else {"object_id": source_ids[0]}
    goal = {"relation": "poured_into", "target_id": "glass_1", **subject}
    result = plan(scene, "pour the requested drinks", choose_goal_and_next(goal))

    assert result["status"] == "success"
    assert result["goal"] == goal
    assert result["final_scene"]["held_object_id"] is None
    starting = {item["object_id"]: item for item in scene["objects"]}
    final = {item["object_id"]: item for item in result["final_scene"]["objects"]}
    assert len(result["actions"]) == len(source_ids) * 6
    for index, object_id in enumerate(source_ids):
        steps = result["actions"][index * 6:(index + 1) * 6]
        assert [step["action"] for step in steps] == [
            "pick_up", "move_to", "tilt_wrist", "return_upright", "move_to", "release",
        ]
        assert {step["object_id"] for step in steps} == {object_id}
        assert [steps[index]["purpose"] for index in (1, 4, 5)] == ["pour", "return", "return"]
        upright = steps[1]["target_transform"]
        assert [upright[index][3] for index in range(3)] == pytest.approx([0.11, 0.22, 0.20])
        assert steps[2]["target_transform"] != upright
        assert steps[2]["angle_rad"] == pytest.approx(2.0)
        assert steps[3]["target_transform"] == upright
        assert final[object_id]["transform"] == starting[object_id]["transform"]
        assert final[object_id]["on_target_id"] == starting[object_id].get("on_target_id")
        assert final[object_id]["poured_into_target_id"] == "glass_1"
    for object_id in {"bottle_1", "can_1"} - set(source_ids):
        assert final[object_id]["poured_into_target_id"] is None


def test_drop_uses_target_local_offsets(scene):
    scene["objects"].extend([
        {"object_id": "trash_1", "tag": "candy_wrapper", "transform": transform(0.4, 0.17, 0.05)},
        {"object_id": "bin_1", "tag": "trash_can", "transform": transform(0.25, 0.37, 0.1),
         "drop_offset_m": [0, 0, 0.14], "inside_offset_m": [0, 0, -0.04]},
    ])
    goal = {"relation": "inside", "object_id": "trash_1", "target_id": "bin_1"}

    result = plan(scene, "drop the trash into the bin", choose_goal_and_next(goal))
    assert result["status"] == "success"
    pick, move, release = result["actions"]
    assert pick == {"action": "pick_up", "object_id": "trash_1"}
    assert move["purpose"] == release["purpose"] == "drop"
    assert move["target_id"] == release["target_id"] == "bin_1"
    assert move["target_transform"][2][3] == pytest.approx(0.24)
    assert release["target_transform"][2][3] == pytest.approx(0.06)
    final = next(item for item in result["final_scene"]["objects"] if item["object_id"] == "trash_1")
    assert final["inside_target_id"] == "bin_1"
    assert final["transform"] == release["target_transform"]
    assert result["final_scene"]["held_object_id"] is None


def test_empty_source_cannot_be_poured_into_another_receiver(scene):
    scene["objects"].extend([
        {"object_id": "bottle_1", "tag": "bottle", "transform": transform(0.4, 0.15, 0.09),
         "poured_into_target_id": "glass_1"},
        {"object_id": "glass_2", "tag": "glass", "transform": transform(0.3, 0.22, 0.055)},
    ])
    goal = {"relation": "poured_into", "object_id": "bottle_1", "target_id": "glass_2"}
    result = plan(scene, "pour bottle_1 into glass_2", choose_goal_and_next(goal))

    assert result["status"] == "no_plan"
    assert result["actions"] == []


@pytest.mark.parametrize(("command", "relation", "state_field"), [
    ("Put object_a inside object_b.", "inside", "inside_target_id"),
    ("Pour object_a into object_b.", "poured_into", "poured_into_target_id"),
    ("Pour object_a onto object_b.", "poured_onto", "poured_onto_target_id"),
])
def test_arbitrary_source_and_target_tags_do_not_gate_actions(command, relation, state_field):
    scene = {"frame_id": "base", "objects": [
        {"object_id": "object_a", "tag": "unclassified source", "transform": transform(0, 0, 0)},
        {"object_id": "object_b", "tag": "unknown target", "transform": transform(1, 0, 0)},
    ]}
    result = plan(scene, command, offline_choose)
    assert result["status"] == "success"
    assert result["goal"] == {"relation": relation, "object_id": "object_a", "target_id": "object_b"}
    assert result["final_scene"]["objects"][0][state_field] == "object_b"


@pytest.fixture
def demo_scene():
    return json.loads((HERE / "demo_scene.json").read_text())


def test_backend_offers_captured_and_composed_actions(demo_scene):
    calls = []

    def select(context, question, options):
        calls.append(context["stage"])
        if context["stage"] == "ground_intent":
            assert set(options) == {*PRIMITIVES, "move_relative", "on", "inside", "poured_into",
                                    "poured_onto", "wave", "mix", "unsupported"}
            return "reach_left"
        if context["stage"] == "ground_source_count":
            return "count_1"
        return next(key for key, object_id in context["candidate_objects"].items() if object_id == "glass_1")

    result = plan(demo_scene, "Reach left toward the glass", select)
    assert calls == ["ground_intent", "ground_source_count", "ground_source"]
    assert result["actions"] == [{"action": "reach_left", "arm": "left", "object_id": "glass_1"}]
    assert result["final_scene"] == validate_scene(demo_scene)


@pytest.mark.parametrize("answer", ["pick_up", "object_999", None])
def test_rejects_unoffered_decisions(demo_scene, answer):
    with pytest.raises(DecisionError, match="not offered"):
        plan(demo_scene, "Reach toward the glass", lambda *_: answer)


def test_no_partial_plan_on_step_limit_or_unsupported_clause(demo_scene):
    command = "Reach toward the glass, then tilt left"
    limited = plan(demo_scene, command, offline_choose, max_steps=1)
    unsupported = plan(demo_scene, "Reach toward the glass, then pick it up", offline_choose)
    assert limited["status"] == "no_plan" and limited["actions"] == []
    assert unsupported["status"] == "unsupported" and unsupported["actions"] == []


def test_rejects_invalid_rotation_before_consulting_backend(demo_scene):
    demo_scene["objects"][0]["transform"][0][0] = 2
    with pytest.raises(ValueError, match="rigid"):
        plan(demo_scene, "Reach", lambda *_: pytest.fail("called with invalid demo_scene"))


def test_grounding_uses_object_ids_and_tags_without_type_allowlist():
    pose = [[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0.03], [0, 0, 0, 1]]
    scene = {"frame_id": "base", "objects": [
        {"object_id": object_id, "tag": "widget", "transform": pose} for object_id in ("first", "second")
    ]}
    assert plan(scene, "Press the widget", offline_choose)["status"] == "clarification_required"
    assert plan(scene, "Press second", offline_choose)["actions"] == [
        {"action": "press_right", "arm": "right", "object_id": "second"},
    ]


def test_relative_move_projects_scene_frame_translation_and_detaches_supports(demo_scene):
    demo_scene["frame_id"] = "camera"
    demo_scene["base_from_frame"] = [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    glass, coaster, bottle = demo_scene["objects"][:3]
    glass["transform"] = [[0, -1, 0, 0.36], [1, 0, 0, -0.18], [0, 0, 1, 0.05], [0, 0, 0, 1]]
    glass.update(on_target_id=coaster["object_id"], poured_into_target_id=bottle["object_id"])
    bottle["inside_target_id"] = glass["object_id"]
    result = plan(demo_scene, "Move the glass 3 cm left, then nudge the glass 5 mm up", offline_choose)
    assert result["status"] == "success"
    assert result["actions"] == [
        {"action": "move_relative", "arm": "left", "object_id": "glass_1", "offset_m": delta}
        for delta in ([0, 0.03, 0], [0, 0, 0.005])
    ]
    projected = result["final_scene"]
    assert projected["base_from_frame"] == demo_scene["base_from_frame"]
    moved = projected["objects"][0]
    assert [row[:3] for row in moved["transform"]] == [row[:3] for row in glass["transform"]]
    assert [row[3] for row in moved["transform"]] == pytest.approx([0.36, -0.15, 0.055, 1])
    assert moved["on_target_id"] is None
    assert moved["poured_into_target_id"] == bottle["object_id"]
    assert projected["objects"][2]["inside_target_id"] is None
    assert projected["objects"][2]["transform"] == bottle["transform"]
    assert glass["transform"][1][3] == -0.18 and glass["on_target_id"] == coaster["object_id"]


def test_model_can_ground_a_relative_move_paraphrase(demo_scene):
    def choose(context, question, options):
        answer = {
            "ground_intent": "move_relative", "ground_direction": "up",
            "ground_source_count": "count_1", "ground_source": "object_1",
        }
        return answer[context["stage"]]

    result = plan(demo_scene, "Elevate the glass by 2 cm", choose)
    assert result["actions"] == [{"action": "move_relative", "object_id": "glass_1",
                                  "arm": "right", "offset_m": [0, 0, 0.02]}]


@pytest.mark.parametrize("distance", ["ten centimeters", "2", "1/2 inch", "3 km"])
def test_model_does_not_replace_unparsed_explicit_distances_with_default(demo_scene, distance):
    def select(context, question, options):
        assert context["stage"] == "ground_intent"
        return "move_relative"

    result = plan(demo_scene, "Elevate the glass by " + distance, select)
    assert result["status"] == "clarification_required" and result["actions"] == []


def test_mixed_actions_keep_each_target_at_its_planned_pose(demo_scene):
    command = ("Move the glass 2 cm up, then mix the glass, then place the glass on the coaster, "
               "then shift the glass 1 cm right, then reach toward the glass.")
    result = plan(demo_scene, command, offline_choose)
    assert result["status"] == "success"
    assert [step["action"] for step in result["actions"]] == [
        "move_relative", "pick_up", "mix_wrist", "move_to", "release",
        "pick_up", "move_to", "release", "move_relative", "reach",
    ]
    mix_return, placement = [a["target_transform"] for a in result["actions"] if a["action"] == "move_to"]
    initial_glass, coaster = demo_scene["objects"][:2]
    start_x, start_y, start_z = [row[3] for row in initial_glass["transform"][:3]]
    coaster_x, coaster_y, coaster_z = [row[3] for row in coaster["transform"][:3]]
    placement_z = coaster_z + coaster["placement_offset_m"][2]
    assert [row[3] for row in mix_return[:3]] == pytest.approx([start_x, start_y, start_z + 0.02])
    assert [row[3] for row in placement[:3]] == pytest.approx([coaster_x, coaster_y, placement_z])
    glass = result["final_scene"]["objects"][0]
    assert [row[3] for row in glass["transform"][:3]] == pytest.approx([coaster_x, coaster_y - 0.01, placement_z])
    assert glass["on_target_id"] is None


def test_failed_later_pour_returns_no_partial_actions_or_changes(demo_scene):
    original = copy.deepcopy(demo_scene)
    result = plan(demo_scene, "Pour the bottle into the glass, then tilt left, then pour the bottle onto the coaster",
                  offline_choose)
    assert result["status"] == "no_plan" and result["actions"] == []
    assert "final_scene" not in result and demo_scene == original
