"""Plan and replay bounded tabletop actions selected by a decision model."""

from collections.abc import Callable
from math import isclose, isfinite
import re

from motion.passive import PRIMITIVES
from .directions import DIRECTIONS, directional_move, distance_m, requested_arm

Choose = Callable[[dict, str, dict[str, str]], str]

INTENTS = {name: description for name, (_, description) in PRIMITIVES.items()}
INTENTS["move_relative"] = "Move a scene object by a distance in a direction from its current pose."
INTENTS["unsupported"] = "The request requires an action outside the available motions."
SUPPORTED = "Available actions are reach, reach_left, tilt_right, tilt_left, press_right, and move_relative."
CLAUSE_BREAK = re.compile(r"\s*(?:;|,?\s+(?:and\s+)?then\s+)\s*", re.IGNORECASE)
RELATION_FIELDS = {
    "on": "on_target_id",
    "inside": "inside_target_id",
    "poured_into": "poured_into_target_id",
    "poured_onto": "poured_onto_target_id",
}
CHOICE_LIMIT = 255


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


def _ground_actions(scene, command, choose):
    context = {"command": command, "scene": scene}
    primitive = _ask(
        choose, {**context, "stage": "ground_intent"},
        "Which robot action is requested? The arm is part of each captured primitive. "
        "A reach points the tool toward a location, and a tilt rotates the wrist. "
        "Use move_relative to translate objects in a direction from their current positions. "
        "Return unsupported if the request requires a different motion or multiple motions.",
        INTENTS,
    )
    if primitive == "unsupported":
        return _result("unsupported", SUPPORTED)
    context["primitive"] = primitive
    if primitive == "move_relative":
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
        offset = [distance * value for value in DIRECTIONS[direction]]
    ids = [obj["object_id"] for obj in scene["objects"]]
    counts = {f"count_{count}": count for count in range(1, len(ids) + 1)}
    options = {
        "none": "Run the motion without a named object.",
        "clarify": "The target description is unclear or the target is absent from the scene.",
    }
    if ids:
        options.update({
            "all": "Every object in the scene without filtering.",
            "group": "A group described by a label, tag, filter, or exclusions.",
            **{key: f"Exactly {count} distinct named objects." for key, count in counts.items()},
        })
    selection = _ask(
        choose, {**context, "stage": "ground_source_count"},
        "Does the command name scene objects to use as motion targets? Do not count an arm or wrist "
        "as a target object. Choose none for a free-space motion, all for everything, and group for "
        "a filter or exclusions. Otherwise count the named target objects.",
        options,
    )
    if primitive == "move_relative" and selection == "none":
        return _result("clarification_required", "Specify which scene object to move.")
    if selection == "clarify":
        return _result("clarification_required", "Specify a target in the scene or request a free-space motion.")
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
        for index in range(counts[selection]):
            target = _select_object(
                choose, {**context, "source_index": index, "selected_source_ids": targets.copy()},
                "ground_source",
                f"Which object is target {index + 1} of {counts[selection]}? Preserve their named order.",
                set(targets),
            )
            if target is None:
                return _result("clarification_required", "Specify distinct, uniquely named targets in the scene.")
            targets.append(target)
    if primitive == "move_relative":
        by_id = {item["object_id"]: item for item in scene["objects"]}
        arm = requested_arm(command)
        actions = []
        for target in targets:
            obj = by_id[target]
            arm_side = arm or _nearest_arm(scene, obj)
            actions.append({"action": primitive, "arm": arm_side, "object_id": target, "offset_m": offset.copy()})
        return {"actions": actions}
    arm = PRIMITIVES[primitive][0]
    return {"actions": [{"action": primitive, "arm": arm, "object_id": target} for target in targets]}


def _nearest_arm(scene, obj):
    position = [row[3] for row in obj["transform"]]
    base = scene.get("base_from_frame")
    y = sum(a * b for a, b in zip(base[1], position)) if base is not None else position[1]
    return "left" if y > 0 else "right"


def _apply_moves(scene, actions):
    by_id = {obj["object_id"]: obj for obj in scene["objects"]}
    for action in actions:
        if action["action"] != "move_relative":
            continue
        object_id = action["object_id"]
        obj = by_id[object_id]
        for row, offset in zip(obj["transform"], action["offset_m"]):
            row[3] += offset
        # Moving a support leaves its former dependants at their own poses.
        for other in by_id.values():
            for field in ("inside_target_id", "on_target_id"):
                if other is obj or other[field] == object_id:
                    other[field] = None


def plan(scene: dict, command: str, choose: Choose, *, max_steps: int | None = None) -> dict:
    """Ground each clause to allowlisted primitives and scene object IDs."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a nonempty string")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    scene = validate_scene(scene)
    actions = []
    for clause in CLAUSE_BREAK.split(command.strip()):
        grounded = _ground_actions(scene, clause, choose)
        if "status" in grounded:
            return grounded
        actions.extend(grounded["actions"])
        if max_steps is not None and len(actions) > max_steps:
            return _result("no_plan", f"The command requires more than {max_steps} steps.")
        _apply_moves(scene, grounded["actions"])
    goal = {"actions": [action["action"] for action in actions]}
    return _result("success", "Motion plan ready.", goal, actions, scene)
