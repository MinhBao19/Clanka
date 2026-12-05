import json

import pytest

from motion.passive import PRIMITIVES
from reasoning.__main__ import HERE
from reasoning.offline import offline_choose
from reasoning.planner import DecisionError, plan, validate_scene


@pytest.fixture
def scene():
    return json.loads((HERE / "demo_scene.json").read_text())


def test_backend_offers_captured_primitives_and_relative_move(scene):
    calls = []

    def select(context, question, options):
        calls.append(context["stage"])
        if context["stage"] == "ground_intent":
            assert set(options) == {*PRIMITIVES, "move_relative", "unsupported"}
            return "reach_left"
        if context["stage"] == "ground_source_count":
            return "count_1"
        return next(key for key, object_id in context["candidate_objects"].items() if object_id == "glass_1")

    result = plan(scene, "Reach left toward the glass", select)
    assert calls == ["ground_intent", "ground_source_count", "ground_source"]
    assert result["actions"] == [{"action": "reach_left", "arm": "left", "object_id": "glass_1"}]
    assert result["final_scene"] == validate_scene(scene)


@pytest.mark.parametrize("answer", ["pick_up", "object_999", None])
def test_rejects_unoffered_decisions(scene, answer):
    with pytest.raises(DecisionError, match="not offered"):
        plan(scene, "Reach toward the glass", lambda *_: answer)


def test_no_partial_plan_on_step_limit_or_unsupported_clause(scene):
    command = "Reach toward the glass, then tilt left"
    limited = plan(scene, command, offline_choose, max_steps=1)
    unsupported = plan(scene, "Reach toward the glass, then pick it up", offline_choose)
    assert limited["status"] == "no_plan" and limited["actions"] == []
    assert unsupported["status"] == "unsupported" and unsupported["actions"] == []


def test_rejects_invalid_rotation_before_consulting_backend(scene):
    scene["objects"][0]["transform"][0][0] = 2
    with pytest.raises(ValueError, match="rigid"):
        plan(scene, "Reach", lambda *_: pytest.fail("called with invalid scene"))


def test_grounding_uses_object_ids_and_tags_without_type_allowlist():
    pose = [[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0.03], [0, 0, 0, 1]]
    scene = {"frame_id": "base", "objects": [
        {"object_id": object_id, "tag": "widget", "transform": pose} for object_id in ("first", "second")
    ]}
    assert plan(scene, "Press the widget", offline_choose)["status"] == "clarification_required"
    assert plan(scene, "Press second", offline_choose)["actions"] == [
        {"action": "press_right", "arm": "right", "object_id": "second"},
    ]


def test_relative_move_projects_scene_frame_translation_and_detaches_supports(scene):
    scene["frame_id"] = "camera"
    scene["base_from_frame"] = [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    glass, coaster, bottle = scene["objects"][:3]
    glass["transform"] = [[0, -1, 0, 0.36], [1, 0, 0, -0.18], [0, 0, 1, 0.05], [0, 0, 0, 1]]
    glass.update(on_target_id=coaster["object_id"], poured_into_target_id=bottle["object_id"])
    bottle["inside_target_id"] = glass["object_id"]
    result = plan(scene, "Move the glass 3 cm left, then nudge the glass 5 mm up", offline_choose)
    assert result["status"] == "success"
    assert result["actions"] == [
        {"action": "move_relative", "arm": "left", "object_id": "glass_1", "offset_m": delta}
        for delta in ([0, 0.03, 0], [0, 0, 0.005])
    ]
    projected = result["final_scene"]
    assert projected["base_from_frame"] == scene["base_from_frame"]
    moved = projected["objects"][0]
    assert [row[:3] for row in moved["transform"]] == [row[:3] for row in glass["transform"]]
    assert [row[3] for row in moved["transform"]] == pytest.approx([0.36, -0.15, 0.055, 1])
    assert moved["on_target_id"] is None
    assert moved["poured_into_target_id"] == bottle["object_id"]
    assert projected["objects"][2]["inside_target_id"] is None
    assert projected["objects"][2]["transform"] == bottle["transform"]
    assert glass["transform"][1][3] == -0.18 and glass["on_target_id"] == coaster["object_id"]


def test_model_can_ground_a_relative_move_paraphrase(scene):
    def choose(context, question, options):
        answer = {
            "ground_intent": "move_relative", "ground_direction": "up",
            "ground_source_count": "count_1", "ground_source": "object_1",
        }
        return answer[context["stage"]]

    result = plan(scene, "Elevate the glass by 2 cm", choose)
    assert result["actions"] == [{"action": "move_relative", "object_id": "glass_1",
                                  "arm": "right", "offset_m": [0, 0, 0.02]}]


@pytest.mark.parametrize("distance", ["ten centimeters", "2", "1/2 inch", "3 km"])
def test_model_does_not_replace_unparsed_explicit_distances_with_default(scene, distance):
    def select(context, question, options):
        assert context["stage"] == "ground_intent"
        return "move_relative"

    result = plan(scene, "Elevate the glass by " + distance, select)
    assert result["status"] == "clarification_required" and result["actions"] == []
