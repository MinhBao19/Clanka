"""Plan and replay bounded tabletop actions selected by a decision model."""

from collections.abc import Callable
from math import cos, isclose, isfinite, sin

from .directions import DIRECTIONS, distance_m

Choose = Callable[[dict, str, dict[str, str]], str]

INTENTS = {
    "on": "Place one or more named objects on a common target.",
    "inside": "Put or drop one or more named objects inside a common target.",
    "poured_into": "Pour liquid from one or more named sources into a common target.",
    "poured_onto": "Pour liquid from one or more named sources onto a common target.",
    "wave": "Lift and wave each named object in the air, then return it to its starting pose.",
    "mix": "Pick up each named object and oscillate the wrist to mix its contents, then return it.",
    "translate": "Move each named object from its current position in the requested direction.",
    "unsupported": "The command requests an action outside the other options.",
}
POUR_RELATIONS = {"poured_into", "poured_onto"}
GESTURES = {"wave": "wave_object", "mix": "mix_wrist"}
RELATION_FIELDS = {
    "on": "on_target_id",
    "inside": "inside_target_id",
    "poured_into": "poured_into_target_id",
    "poured_onto": "poured_onto_target_id",
}
CHOICE_LIMIT = 255
POUR_ANGLE_RAD = 2.0


class DecisionError(RuntimeError):
    """The decision model returned a response outside the offered choices."""


def _real(value) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _transform(value, object_id: str) -> list[list[float]]:
    error = f"{object_id}: transform must be a finite rigid 4×4 matrix"
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(error)
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 4 or not all(map(_real, row)):
            raise ValueError(error)

    matrix = [list(map(float, row)) for row in value]
    if matrix[3] != [0.0, 0.0, 0.0, 1.0]:
        raise ValueError(error)
    x, y, z = (row[:3] for row in matrix[:3])
    cross = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2],
             x[0] * y[1] - x[1] * y[0]]
    if any(not isclose(sum(v * v for v in row), 1.0, abs_tol=1e-5) for row in (x, y, z)):
        raise ValueError(error)
    if any(not isclose(a, b, abs_tol=1e-5) for a, b in zip(cross, z)):
        raise ValueError(error)
    return matrix


def _offset(item: dict, name: str, default) -> list[float]:
    offset = item.get(name, default)
    if _real(offset):
        offset = [0, 0, offset]
    if not isinstance(offset, (list, tuple)) or len(offset) != 3 or not all(map(_real, offset)):
        raise ValueError(f"{item['object_id']}: {name} must be three finite numbers or a Z offset")
    return list(map(float, offset))


def _related_object_id(item: dict, name: str) -> str | None:
    object_id = item.get(name)
    if object_id is not None and (not isinstance(object_id, str) or not object_id.strip()):
        raise ValueError(f"{item['object_id']}: {name} must be an object ID")
    return object_id


def validate_scene(scene: dict) -> dict:
    if not isinstance(scene, dict):
        raise ValueError("scene must be an object with frame_id and objects")
    frame_id = scene.get("frame_id")
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("scene.frame_id must be a nonempty string")
    if not isinstance(scene.get("objects"), list):
        raise ValueError("scene.objects must be a list")

    objects = {}
    for item in scene["objects"]:
        if not isinstance(item, dict):
            raise ValueError("each scene object must be a JSON object")
        object_id, tag = item.get("object_id"), item.get("tag")
        if not isinstance(object_id, str) or not object_id.strip() or object_id in objects:
            raise ValueError("scene object IDs must be unique nonempty strings")
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"{object_id}: tag must be a nonempty string")
        label = item.get("display_label", item.get("label", tag))
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{object_id}: display label must be a nonempty string")
        objects[object_id] = {
            "object_id": object_id,
            "tag": tag,
            "display_label": label,
            "transform": _transform(item.get("transform"), object_id),
            "placement_offset_m": _offset(item, "placement_offset_m", 0),
            "pour_offset_m": _offset(item, "pour_offset_m", [0, 0.055, 0.16]),
            "drop_offset_m": _offset(item, "drop_offset_m", 0.12),
            "inside_offset_m": _offset(item, "inside_offset_m", 0),
            **{field: _related_object_id(item, field) for field in RELATION_FIELDS.values()},
        }
        size = item.get("size_m")
        if size is not None:
            if (not isinstance(size, (list, tuple)) or len(size) != 3
                    or any(not _real(value) or value <= 0 for value in size)):
                raise ValueError(f"{object_id}: size_m must be three positive finite extents")
            source = item.get("size_source") or "provided"
            if not isinstance(source, str):
                raise ValueError(f"{object_id}: size_source must be a string")
            objects[object_id].update(size_m=list(map(float, size)), size_source=source)

    for item in objects.values():
        object_id = item["object_id"]
        for field in RELATION_FIELDS.values():
            target_id = item[field]
            if target_id is not None and (target_id == object_id or target_id not in objects):
                raise ValueError(f"{object_id}: invalid {field}")
        if item["inside_target_id"] and item["on_target_id"]:
            raise ValueError(f"{object_id}: cannot be both inside and on a target")
        if item["poured_into_target_id"] and item["poured_onto_target_id"]:
            raise ValueError(f"{object_id}: two pour destinations are recorded")
        if object_id in _ancestors(object_id, objects):
            raise ValueError(f"{object_id}: cyclic position relationship")
    return {"frame_id": frame_id, "objects": list(objects.values())}


def _ancestors(object_id: str, objects: dict) -> set[str]:
    seen = set()
    while True:
        item = objects[object_id]
        parent = item["on_target_id"] or item["inside_target_id"]
        if parent is None or parent in seen:
            return seen
        seen.add(parent)
        object_id = parent


def _result(status: str, message: str, goal=None, actions=None, final_scene=None) -> dict:
    result = {"status": status, "message": message, "goal": goal, "actions": actions or []}
    if final_scene is not None:
        result["final_scene"] = final_scene
    return result


def _ask(choose: Choose, context: dict, question: str, options: dict[str, str]) -> str:
    if len(options) > CHOICE_LIMIT:
        raise ValueError(f"too many options for one decision (limit {CHOICE_LIMIT})")
    answer = choose(context, question, options)
    if not isinstance(answer, str) or answer not in options:
        raise DecisionError("the decision model returned an option that was not offered")
    return answer


def _select_object(
    choose: Choose, context: dict, stage: str, question: str, excluded: set[str]
) -> str | None:
    candidates = {
        f"object_{index}": obj for index, obj in enumerate(context["scene"]["objects"], 1)
        if obj["object_id"] not in excluded
    }
    if not candidates:
        return None
    candidate_ids = {key: obj["object_id"] for key, obj in candidates.items()}
    options = {
        key: f"{obj['display_label']} (ID {obj['object_id']}, tag {obj['tag']})"
        for key, obj in candidates.items()
    }
    options["clarify"] = "The command does not identify exactly one of these objects for this role."
    choice = _ask(
        choose, {**context, "stage": stage, "candidate_objects": candidate_ids}, question, options
    )
    return candidate_ids.get(choice)


def _select_group(choose: Choose, context: dict, candidates: list[str]) -> list[str] | None:
    sources = []
    for object_id in candidates:
        choice = _ask(
            choose,
            {**context, "stage": "ground_source_member", "candidate_object_id": object_id},
            "Does the group of source objects described in the command include this object? "
            "Apply words such as all, every, except and but, and any label, ID or tag filter. "
            "If an ambiguous reference prevents deciding membership, choose clarify.",
            {
                "include": "This object meets the source group description and is not excluded.",
                "exclude": "This object is outside the source group or is explicitly excluded.",
                "clarify": "The command and scene do not determine whether this object belongs.",
            },
        )
        if choice == "clarify":
            return None
        if choice == "include":
            sources.append(object_id)
    return sources


def _ground_goal(scene: dict, command: str, choose: Choose) -> dict:
    context = {"command": command, "scene": scene}
    relation = _ask(
        choose,
        {**context, "stage": "ground_intent"},
        "What action does the command request? Distinguish moving a solid object from pouring "
        "liquid. For pouring, distinguish into from onto. A direction like ten centimeters left "
        "requests a relative move. Relative moves, waving, and mixing need no destination object. "
        "Classify the request by the command, regardless of the objects' type tags.",
        INTENTS,
    )
    if relation == "unsupported":
        return _result("unsupported", "Supported tasks include relative moves, placing, pouring, waving, and mixing.")

    context["relation"] = relation
    goal = {"relation": relation}
    target_id = None
    if relation in RELATION_FIELDS:
        target_id = _select_object(
            choose, context, "ground_target",
            "Which object is the destination named in the command? Use all offered objects. "
            "Choose clarify if the command does not identify a unique destination.", set(),
        )
        if target_id is None:
            return _result("clarification_required", "Specify a unique destination in the scene.")
        context["target_id"] = goal["target_id"] = target_id
    elif relation == "translate":
        distance = distance_m(command)
        if distance is None:
            return _result("clarification_required", "Specify one positive distance with units, such as 10 cm.")
        direction = _ask(
            choose, {**context, "stage": "ground_direction"},
            "Which single direction does the command request for all named objects? In the scene "
            "frame, +X is forward, +Y is left, and +Z is up. Use clarify for an ambiguous direction.",
            {**{key: key.replace("_", " ") for key in DIRECTIONS}, "clarify": "No single direction is clear."},
        )
        if direction == "clarify":
            return _result("clarification_required", "Specify one direction for the move.")
        goal.update(direction=direction, offset_m=[axis * distance for axis in DIRECTIONS[direction]])

    candidates = [obj["object_id"] for obj in scene["objects"] if obj["object_id"] != target_id]
    if not candidates and target_id is None:
        return _result("clarification_required", "There are no objects in the scene.")
    counts = {f"count_{count}": count for count in range(1, len(candidates) + 1)}
    selection = _ask(
        choose,
        {**context, "stage": "ground_source_count"},
        "How does the command specify its source objects? Choose all for everything, excluding "
        "the destination when there is one. Choose group for a filtered or exception-based group such as "
        "all cups or everything except the bottle. For a named list, count distinct source "
        "objects. Do not count the destination or split a single object's name.",
        {
            "all": "Every offered object, without further filtering.",
            "group": "A group described by a filter or named exclusions.",
            **{key: f"Exactly {count} distinct named source objects." for key, count in counts.items()},
            "clarify": "The source description is unclear or the named count exceeds the scene.",
        },
    )
    if selection == "clarify":
        return _result("clarification_required", "Specify the sources as distinct objects in the scene.")
    if selection == "all":
        return {"goal": {**goal, "object_ids": candidates}}
    if selection == "group":
        sources = _select_group(choose, context, candidates)
        if sources is None:
            return _result("clarification_required", "Specify an unambiguous source group or exclusion.")
        if not sources:
            return _result("clarification_required", "No objects in the scene match the source group.")
        return {"goal": {**goal, "object_ids": sources}}

    context["source_count"] = count = counts[selection]
    sources = []
    for index in range(count):
        source_id = _select_object(
            choose,
            {**context, "source_index": index, "selected_source_ids": sources.copy()},
            "ground_source",
            f"Which object is source {index + 1} of {count} named in the command? "
            "Use all offered objects regardless of tag, and preserve the named order. "
            "Choose clarify if the command does not identify a unique source.",
            {target_id, *sources},
        )
        if source_id is None:
            return _result("clarification_required", "Specify distinct, uniquely named sources in the scene.")
        sources.append(source_id)
    sources_field = {"object_id": sources[0]} if count == 1 else {"object_ids": sources}
    return {"goal": {**goal, **sources_field}}


def _offset_transform(target: dict, offset_name: str) -> list[list[float]]:
    transform = [row.copy() for row in target["transform"]]
    offset = target[offset_name]
    for row in transform[:3]:
        row[3] += sum(coefficient * distance for coefficient, distance in zip(row[:3], offset))
    return transform


def _goal_object_ids(goal: dict) -> list[str]:
    return goal["object_ids"] if "object_ids" in goal else [goal["object_id"]]


def _gesture_plan(scene: dict, goal: dict, max_steps: int | None) -> dict:
    source_ids = _goal_object_ids(goal)
    if max_steps is not None and max_steps < 4 * len(source_ids):
        return _result("no_plan", f"The goal was not reached within {max_steps} steps.", goal)
    objects = {obj["object_id"]: obj for obj in scene["objects"]}
    gesture = GESTURES[goal["relation"]]
    steps = []
    for object_id in source_ids:
        origin = objects[object_id]["transform"]
        steps.extend([
            {"action": "pick_up", "object_id": object_id},
            {"action": gesture, "object_id": object_id},
            {"action": "move_to", "purpose": "return", "object_id": object_id, "target_transform": origin},
            {"action": "release", "purpose": "return", "object_id": object_id},
        ])
    scene["held_object_id"] = None
    return _result("success", "The goal is satisfied in the simulated scene.", goal, steps, scene)


def _translation_plan(scene: dict, goal: dict, max_steps: int | None) -> dict:
    source_ids = _goal_object_ids(goal)
    if max_steps is not None and max_steps < 3 * len(source_ids):
        return _result("no_plan", f"The goal was not reached within {max_steps} steps.", goal)
    objects = {obj["object_id"]: obj for obj in scene["objects"]}
    moved = set(source_ids)
    steps = []
    for object_id in source_ids:
        obj = objects[object_id]
        transform = [row.copy() for row in obj["transform"]]
        for row, offset in zip(transform[:3], goal["offset_m"]):
            row[3] += offset
        if not all(isfinite(row[3]) for row in transform[:3]):
            return _result("no_plan", "The requested move produces a non-finite position.", goal)
        steps.extend([
            {"action": "pick_up", "object_id": object_id},
            {"action": "move_to", "purpose": "translate", "object_id": object_id, "target_transform": transform},
            {"action": "release", "object_id": object_id},
        ])
        obj["transform"] = transform
    for object_id, obj in objects.items():
        for field in ("on_target_id", "inside_target_id"):
            if object_id in moved or obj[field] in moved:
                obj[field] = None
    scene["held_object_id"] = None
    return _result("success", "The goal is satisfied in the simulated scene.", goal, steps, scene)


def _goal_met(goal: dict, objects: dict, held: str | None) -> bool:
    relation_field = RELATION_FIELDS[goal["relation"]]
    return held is None and all(
        objects[object_id][relation_field] == goal["target_id"] for object_id in _goal_object_ids(goal)
    )


def _tilted_transform(upright: list[list[float]]) -> list[list[float]]:
    sine, cosine = sin(POUR_ANGLE_RAD), cos(POUR_ANGLE_RAD)
    return [
        [x, cosine * y + sine * z, -sine * y + cosine * z, position]
        for x, y, z, position in upright[:3]
    ] + [upright[3].copy()]


def _task_actions(goal: dict, objects: dict, held: str | None, phase: str, origins: dict) -> list[dict]:
    target_id = goal["target_id"]
    target = objects[target_id]
    relation = goal["relation"]
    pouring = relation in POUR_RELATIONS
    if held is None:
        # Relocating an ancestor onto or inside one of its descendants would
        # create a cycle. Liquid transfers do not change these relationships.
        excluded = set() if pouring else _ancestors(target_id, objects)
        return [
            {"action": "pick_up", "object_id": object_id}
            for object_id in _goal_object_ids(goal)
            if object_id not in excluded
            and objects[object_id][RELATION_FIELDS[relation]] != target_id
            and (not pouring or not (objects[object_id]["poured_into_target_id"]
                                    or objects[object_id]["poured_onto_target_id"]))
        ]
    if not pouring:
        if phase == "picked":
            if relation == "inside":
                return [{"action": "move_to", "purpose": "drop", "object_id": held, "target_id": target_id,
                         "target_transform": _offset_transform(target, "drop_offset_m")}]
            return [{"action": "move_to", "object_id": held, "target_id": target_id,
                     "target_transform": _offset_transform(target, "placement_offset_m")}]
        if relation == "inside":
            return [{"action": "release", "purpose": "drop", "object_id": held, "target_id": target_id,
                     "target_transform": _offset_transform(target, "inside_offset_m")}]
        return [{"action": "release", "object_id": held, "target_id": target_id}]

    stage = _offset_transform(target, "pour_offset_m")
    if phase == "picked":
        return [{"action": "move_to", "purpose": "pour", "object_id": held, "target_id": target_id,
                 "target_transform": stage, "relation": relation}]
    if phase == "pour":
        return [{"action": "tilt_wrist", "object_id": held, "target_id": target_id,
                 "angle_rad": POUR_ANGLE_RAD, "axis_object": [1, 0, 0],
                 "target_transform": _tilted_transform(stage), "relation": relation}]
    if phase == "tilted":
        return [{"action": "return_upright", "object_id": held, "target_id": target_id,
                 "target_transform": stage}]
    if phase == "upright":
        return [{"action": "move_to", "purpose": "return", "object_id": held, "target_id": held,
                 "target_transform": origins[held]["transform"]}]
    return [{"action": "release", "purpose": "return", "object_id": held, "target_id": held}]


def plan(scene: dict, command: str, choose: Choose, *, max_steps: int | None = None) -> dict:
    """Ground the command, then replay its actions in source order."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a nonempty string")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    command = command.strip()
    scene = validate_scene(scene)
    grounded = _ground_goal(scene, command, choose)
    if "status" in grounded:
        return grounded
    goal = grounded["goal"]
    if goal["relation"] in GESTURES:
        return _gesture_plan(scene, goal, max_steps)
    if goal["relation"] == "translate":
        return _translation_plan(scene, goal, max_steps)
    if max_steps is None:
        steps_per_source = 6 if goal["relation"] in POUR_RELATIONS else 3
        max_steps = steps_per_source * len(_goal_object_ids(goal))
    objects = {obj["object_id"]: obj for obj in scene["objects"]}
    origins = {object_id: obj.copy() for object_id, obj in objects.items()}
    held = staged = None
    phase = ""
    visited = set()
    instructions = []

    for step in range(max_steps + 1):
        if _goal_met(goal, objects, held):
            scene["held_object_id"] = None
            return _result("success", "The goal is satisfied in the simulated scene.",
                           goal, instructions, scene)
        if step == max_steps:
            break

        state = (held, staged, phase, tuple(
            tuple(obj[field] for field in RELATION_FIELDS.values())
            for obj in objects.values()
        ))
        if state in visited:
            return _result("no_plan", "The simulated state repeated before reaching the goal.", goal)
        visited.add(state)
        available = _task_actions(goal, objects, held, phase, origins)
        if not available:
            return _result("no_plan", "The current state has no available action.", goal)

        action = available[0]
        instructions.append(action)
        obj = objects[action["object_id"]]
        action_type = action["action"]
        purpose = action.get("purpose")
        if action_type == "pick_up":
            held = obj["object_id"]
            obj["on_target_id"] = None
            obj["inside_target_id"] = None
            phase = "picked"
        elif action_type == "move_to":
            staged = action["target_id"]
            obj["transform"] = action["target_transform"]
            phase = purpose or "place"
        elif action_type == "tilt_wrist":
            obj["transform"] = action["target_transform"]
            obj[RELATION_FIELDS[action["relation"]]] = action["target_id"]
            phase = "tilted"
        elif action_type == "return_upright":
            obj["transform"] = action["target_transform"]
            phase = "upright"
        else:
            if purpose == "drop":
                obj["inside_target_id"] = action["target_id"]
                obj["transform"] = action["target_transform"]
            elif purpose == "return":
                obj["on_target_id"] = origins[held]["on_target_id"]
                obj["inside_target_id"] = origins[held]["inside_target_id"]
            else:
                obj["on_target_id"] = staged
            held = staged = None
            phase = ""

    return _result("no_plan", f"The goal was not reached within {max_steps} steps.", goal)
