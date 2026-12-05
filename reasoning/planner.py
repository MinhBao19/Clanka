"""Plan and replay bounded tabletop actions selected by a decision model."""

from collections.abc import Callable
from math import cos, isclose, isfinite, sin
import re

from motion.passive import PRIMITIVES
from .directions import DIRECTIONS, directional_move, distance_m, requested_arm, without_arm_suffix

Choose = Callable[[dict, str, dict[str, str]], str]

INTENTS = {
    "on": "Place one or more named objects on a common target.",
    "inside": "Put or drop one or more named objects inside a common target.",
    "poured_into": "Pour liquid from one or more named sources into a common target.",
    "poured_onto": "Pour liquid from one or more named sources onto a common target.",
    "wave": "Lift and wave each named object in the air, then return it to its starting pose.",
    "mix": "Pick up each named object and oscillate the wrist to mix its contents, then return it.",
    **{name: description for name, (_, description) in PRIMITIVES.items()},
    "move_relative": "Move each named object from its current position in the requested direction.",
    "unsupported": "The command requests an action outside the other options.",
}
POUR_RELATIONS = {"poured_into", "poured_onto"}
GESTURES = {"wave": "wave_object", "mix": "mix_wrist"}
SUPPORTED = "Available motions include placement, drop, pour, wave, mix, relative move, reach, tilt, and press."
CLAUSE_BREAK = re.compile(r"\s*(?:;|,?\s+(?:and\s+)?then\s+)\s*", re.IGNORECASE)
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
    result = {"frame_id": frame_id, "objects": list(objects.values())}
    if "base_from_frame" in scene:
        result["base_from_frame"] = _transform(scene["base_from_frame"], "base_from_frame")
    return result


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
            "Does the group of target objects described in the command include this object? "
            "Apply words such as all, every, except and but, and any label, ID or tag filter. "
            "If an ambiguous reference prevents deciding membership, choose clarify.",
            {
                "include": "This object meets the target group description and is not excluded.",
                "exclude": "This object is outside the target group or is explicitly excluded.",
                "clarify": "The command and scene do not determine whether this object belongs.",
            },
        )
        if choice == "clarify":
            return None
        if choice == "include":
            sources.append(object_id)
    return sources


def _ground_goal(scene, command, choose):
    context = {"command": command, "scene": scene}
    intent = _ask(
        choose, {**context, "stage": "ground_intent"},
        "Which task does this clause request? Distinguish placement and dropping from pouring into or onto. "
        "The arm is part of each captured primitive. "
        "A reach points the tool toward a location, and a tilt rotates the wrist. "
        "Use move_relative to translate objects in a direction from their current positions. "
        "Select the requested task regardless of object tags and source count.",
        INTENTS,
    )
    if intent == "unsupported":
        return _result("unsupported", SUPPORTED)
    context["relation"] = intent
    goal = {"relation": intent}
    destination = None
    if intent in RELATION_FIELDS:
        destination = _select_object(
            choose, context, "ground_target", "Which object is the common destination?", set(),
        )
        if destination is None:
            return _result("clarification_required", "Specify a unique destination in the scene.")
        context["target_id"] = goal["target_id"] = destination
    if intent == "move_relative":
        distance = distance_m(command)
        if distance is None:
            return _result("clarification_required", "Specify one positive distance with units, such as 2 cm.")
        move = directional_move(command)
        direction = move[1] if move else _ask(
            choose, {**context, "stage": "ground_direction"},
            "Which single scene-frame direction should all named objects move? "
            "+X is forward, +Y is left, and +Z is up. Choose clarify for an ambiguous direction.",
            {**{key: key.replace("_", " ") for key in DIRECTIONS}, "clarify": "No single direction is clear."},
        )
        if direction == "clarify":
            return _result("clarification_required", "Specify a single direction for the move.")
        goal.update(direction=direction, offset_m=[distance * value for value in DIRECTIONS[direction]])
        if arm := requested_arm(command):
            goal["arm"] = arm
    ids = [obj["object_id"] for obj in scene["objects"] if obj["object_id"] != destination]
    if not ids and intent not in PRIMITIVES:
        return _result("clarification_required", "Specify a source object distinct from the destination.")
    counts = {f"count_{count}": count for count in range(1, len(ids) + 1)}
    options = {
        "clarify": "The target description is unclear or the target is absent from the scene.",
    }
    if intent in PRIMITIVES:
        options["none"] = "Run the motion without a named object."
    if ids:
        options.update({
            "all": "Every object in the scene without filtering.",
            "group": "A group described by a label, tag, filter, or exclusions.",
            **{key: f"Exactly {count} distinct named objects." for key, count in counts.items()},
        })
    selection = _ask(
        choose, {**context, "stage": "ground_source_count"},
        "Which objects does this clause act on? Exclude the destination, arm, and wrist when counting. "
        "Choose all for everything else and group for a filter or exclusion. Preserve named source order. "
        "Choose none for a free-space motion if offered.",
        options,
    )
    if selection == "clarify":
        return _result("clarification_required", "Specify which scene objects the action should use.")
    if selection == "none":
        targets = [None]
    elif selection == "all":
        targets = ids
    elif selection == "group":
        targets = _select_group(choose, context, ids)
        if not targets:
            return _result("clarification_required", "No unambiguous objects match the target group.")
    else:
        targets = []
        count = context["source_count"] = counts[selection]
        for index in range(count):
            target = _select_object(
                choose, {**context, "source_index": index, "selected_source_ids": targets.copy()},
                "ground_source",
                f"Which object is source {index + 1} of {count}? Preserve their named order.",
                {destination, *targets},
            )
            if target is None:
                return _result("clarification_required", "Specify distinct, uniquely named targets in the scene.")
            targets.append(target)
    if selection in ("all", "group") or len(targets) != 1:
        goal["object_ids"] = targets
    else:
        goal["object_id"] = targets[0]
    return {"goal": goal}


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


def _relation_plan(scene: dict, goal: dict, max_steps: int | None, *, tabletop_geometry=False) -> dict:
    if max_steps is None:
        steps_per_source = 6 if goal["relation"] in POUR_RELATIONS else 3
        max_steps = steps_per_source * len(_goal_object_ids(goal))
    objects = {obj["object_id"]: obj for obj in scene["objects"]}
    origins = {object_id: obj.copy() for object_id, obj in objects.items()}
    relation = goal["relation"]
    use_geometry = tabletop_geometry and relation in {"on", "inside"}
    base = scene.get("base_from_frame")
    if use_geometry:
        from motion.placement import placement_transforms, validate_placement

        for object_id in _goal_object_ids(goal):
            if objects[object_id][RELATION_FIELDS[relation]] == goal["target_id"]:
                try:
                    validate_placement(objects, object_id, goal["target_id"], relation, base_from_frame=base)
                except ValueError as error:
                    return _result("no_plan", str(error), goal)
    held = staged = None
    settling = None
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
        obj = objects[action["object_id"]]
        action_type = action["action"]
        purpose = action.get("purpose")
        if use_geometry and action_type == "move_to":
            try:
                arrival, settling = placement_transforms(objects, held, action["target_id"], relation,
                                                         base_from_frame=base)
            except ValueError as error:
                return _result("no_plan", str(error), goal)
            action["target_transform"] = arrival
        if use_geometry and action_type == "release" and purpose == "drop":
            action["target_transform"] = settling
        instructions.append(action)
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


def _nearest_arm(scene, obj):
    position = [row[3] for row in obj["transform"]]
    base = scene.get("base_from_frame")
    y = sum(a * b for a, b in zip(base[1], position)) if base is not None else position[1]
    return "left" if y > 0 else "right"


def _plan_clause(scene, goal, max_steps, *, tabletop_geometry=False):
    kind = goal["relation"]
    if kind in GESTURES:
        return _gesture_plan(scene, goal, max_steps)
    if kind in RELATION_FIELDS:
        return _relation_plan(scene, goal, max_steps, tabletop_geometry=tabletop_geometry)
    sources = _goal_object_ids(goal)
    if max_steps is not None and len(sources) > max_steps:
        return _result("no_plan", "The command exceeds the available action steps.", goal)
    if kind in PRIMITIVES:
        actions = [{"action": kind, "arm": PRIMITIVES[kind][0], "object_id": obj} for obj in sources]
        return _result("success", "Motion plan ready.", goal, actions, scene)

    by_id = {obj["object_id"]: obj for obj in scene["objects"]}
    actions = []
    for object_id in sources:
        obj = by_id[object_id]
        arm = goal.get("arm") or _nearest_arm(scene, obj)
        offset = goal["offset_m"]
        actions.append({"action": "move_relative", "arm": arm, "object_id": object_id, "offset_m": offset.copy()})
        # A previous action can still refer to the object's old transform as a keyframe.
        transform = [row.copy() for row in obj["transform"]]
        for row, distance in zip(transform, offset):
            row[3] += distance
            if not isfinite(row[3]):
                return _result("no_plan", "The requested move produces a non-finite position.", goal)
        obj["transform"] = transform
    moved = set(sources)
    for obj in by_id.values():
        for field in ("inside_target_id", "on_target_id"):
            if obj["object_id"] in moved or obj[field] in moved:
                obj[field] = None
    return _result("success", "Motion plan ready.", goal, actions, scene)


def plan(scene: dict, command: str, choose: Choose, *, max_steps: int | None = None,
         respect_manipulation_arm: bool = False, tabletop_geometry: bool = False) -> dict:
    """Ground each clause to allowlisted primitives and scene object IDs."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a nonempty string")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    scene = validate_scene(scene)
    actions, goals = [], []
    for clause in CLAUSE_BREAK.split(command.strip()):
        arm = requested_arm(clause) if respect_manipulation_arm else None
        grounded = _ground_goal(scene, without_arm_suffix(clause) if arm else clause, choose)
        if "status" in grounded:
            return grounded
        goal = grounded["goal"]
        if arm:
            relation = goal["relation"]
            if relation in PRIMITIVES and PRIMITIVES[relation][0] != arm:
                primitive = relation.removesuffix("_left").removesuffix("_right")
                variant = "reach" if primitive == "reach" and arm == "right" else f"{primitive}_{arm}"
                if variant not in PRIMITIVES:
                    return _result("unsupported", f"The {primitive} motion is unavailable for the {arm} arm.")
                goal["relation"] = variant
            elif relation not in PRIMITIVES:
                goal["arm"] = arm
        remaining = None if max_steps is None else max_steps - len(actions)
        result = _plan_clause(scene, goal, remaining, tabletop_geometry=tabletop_geometry)
        if result["status"] != "success":
            return result
        if arm:
            for action in result["actions"]:
                if action["action"] == "pick_up":
                    action["arm"] = arm
        goals.append(goal)
        actions.extend(result["actions"])
    goal = goals[0] if len(goals) == 1 else {"goals": goals}
    if goal.get("relation") not in RELATION_FIELDS and goal.get("relation") not in GESTURES:
        goal["actions"] = [action["action"] for action in actions]
    return _result("success", "Motion plan ready.", goal, actions, scene)
