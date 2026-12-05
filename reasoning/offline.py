"""Deterministic decision substitute for the simulator and offline tests."""

import re

from .directions import directional_move

COMMAND = re.compile(
    r"^(reach|tilt|press)(?=[\s_]|$)[\s_]*(.*)$", re.IGNORECASE,
)
LIMB = re.compile(
    r"^(?:with (?:the |your )?)?(?:(?:the |your )?wrist (?:to the )?)?"
    r"(?P<side>left|right)(?: (?:arm|wrist|hand))?(?=\s|$)\s*", re.IGNORECASE,
)
TARGET_PREFIX = re.compile(r"^(?:towards?|for|to|at|near|over|on)\s+", re.IGNORECASE)
COMMANDS = (
    ("poured_into", re.compile(
        r"(?:pour|empty)\s+(?:the contents of\s+|from\s+)?(.+?)\s+(?:into|in)\s+(.+)",
        re.IGNORECASE,
    )),
    ("poured_onto", re.compile(
        r"(?:pour|empty)\s+(?:the contents of\s+|from\s+)?(.+?)\s+(?:on\s+top\s+of|onto|on)\s+(.+)",
        re.IGNORECASE,
    )),
    ("inside", re.compile(
        r"(?:(?:drop|throw|toss|put|place|move|set)\s+(?:away\s+)?|dispose\s+of\s+)"
        r"(.+?)\s+(?:inside|into|in)\s+(.+)",
        re.IGNORECASE,
    )),
    ("on", re.compile(
        r"(?:move|put|place|set)\s+(.+?)\s+(?:on\s+top\s+of|onto|on|to)\s+(.+)",
        re.IGNORECASE,
    )),
)
GESTURE_COMMANDS = (
    ("wave", re.compile(r"wave\s+(.+?)(?:\s+around)?(?:\s+in\s+the\s+air)?", re.IGNORECASE)),
    ("mix", re.compile(
        r"(?:(?:spin|rotate|turn)\s+(?:the\s+)?wrist\s+to\s+)?(?:mix|stir|swirl|shake)\s+(?:up\s+)?"
        r"(?:the\s+contents\s+(?:of|in)\s+|(?:what's|what\s+is)\s+in\s+)?(.+)",
        re.IGNORECASE,
    )),
)
TRASH_NAMES = {("trash",), ("rubbish",), ("garbage",), ("waste",)}
BIN_NAMES = {
    ("bin",), ("trash", "bin"), ("trash", "can"), ("garbage", "bin"),
    ("garbage", "can"), ("waste", "bin"), ("rubbish", "bin"),
}
GENERIC_GROUPS = {"item", "items", "object", "objects", "thing", "things", "stuff", "them"}
EXCLUSION = re.compile(r"\s+(?:except(?:\s+for)?|but)(?:\s+|$)", re.IGNORECASE)


def _words(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", value.lower()))


def _aliases(obj: dict) -> set[tuple[str, ...]]:
    tag = _words(obj["tag"])
    names = {_words(obj["object_id"]), tag, tag[-1:], _words(obj["display_label"])} - {()}
    if tag in TRASH_NAMES:
        return names | TRASH_NAMES
    if tag in BIN_NAMES:
        return names | BIN_NAMES
    return names


def _noun_phrase(value: str) -> tuple[str, ...]:
    words = _words(value)
    if words and words[0] in {"the", "a", "an", "my"}:
        return words[1:]
    return words


def _source_references(source: str, objects: list[dict]) -> list[tuple[str, ...]]:
    reference = _noun_phrase(source)
    if any(reference in _aliases(obj) for obj in objects):
        return [reference]

    source = re.sub(r"^both\s+", "", source, flags=re.IGNORECASE)
    parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", source, flags=re.IGNORECASE)
    return [_noun_phrase(part) for part in parts]


def _parse_command(command: str) -> tuple[str, str, tuple[str, ...]] | None:
    command = re.sub(r"^please\s+", "", command.strip(), flags=re.IGNORECASE)
    if movement := directional_move(command):
        source, direction = movement
        return "move_relative", source, (direction,)
    for relation, pattern in COMMANDS:
        if match := pattern.fullmatch(command):
            source, target = match.groups()
            group = _group_description(source)
            if group is not None and group[1] is None:
                target, *exclusions = EXCLUSION.split(target, maxsplit=1)
                if exclusions:
                    source += " except " + exclusions[0]
            return relation, source, _noun_phrase(target)
    command = command.rstrip(".!?")
    for relation, pattern in GESTURE_COMMANDS:
        if match := pattern.fullmatch(command):
            return relation, match[1], ()
    match = COMMAND.fullmatch(command)
    if match is None:
        return None
    verb, phrase = match[1].lower(), match[2]
    side = LIMB.match(phrase)
    if side:
        phrase = phrase[side.end():]
    arm = side["side"].lower() if side else "right"
    if verb == "press" and arm == "left":
        return None
    primitive = "reach" if verb == "reach" and arm == "right" else f"{verb}_{arm}"
    return primitive, TARGET_PREFIX.sub("", phrase), ()


def _group_description(source: str) -> tuple[tuple[str, ...], str | None] | None:
    group, *exclusions = EXCLUSION.split(source, maxsplit=1)
    words = _noun_phrase(group)
    if words in {("rest",), ("remaining", "items"), ("remaining", "objects")}:
        return (), exclusions[0] if exclusions else None
    if not words or words[0] not in {"all", "every", "everything"}:
        return None

    noun = words[1:]
    while noun and noun[0] in {"of", "the", "other", "these", "those", "else"}:
        noun = noun[1:]
    if len(noun) == 1 and noun[0] in GENERIC_GROUPS:
        noun = ()
    return noun, exclusions[0] if exclusions else None


def _plural(word: str) -> str:
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if len(word) > 1 and word.endswith("y") and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _group_member(
    group: tuple[tuple[str, ...], str | None], candidate_id: str, objects: dict,
) -> str:
    noun, exclusions = group
    excluded_ids = set()
    if exclusions is not None:
        for reference in _source_references(exclusions, list(objects.values())):
            matches = [object_id for object_id, obj in objects.items() if reference in _aliases(obj)]
            if len(matches) != 1:
                return "clarify"
            excluded_ids.add(matches[0])
    if candidate_id in excluded_ids:
        return "exclude"
    if not noun or any(
        noun == alias or noun == (*alias[:-1], _plural(alias[-1]))
        for alias in _aliases(objects[candidate_id])
    ):
        return "include"
    return "exclude"


def offline_choose(context: dict, question: str, options: dict[str, str]) -> str:
    stage = context["stage"]
    parsed = _parse_command(context["command"])
    if parsed is None:
        return "unsupported" if stage == "ground_intent" else "clarify"

    relation, source, target = parsed
    if stage == "ground_intent":
        return relation if relation in options else "unsupported"
    if stage == "ground_direction":
        return target[0] if relation == "move_relative" and target[0] in options else "clarify"

    scene_objects = context["scene"]["objects"]
    group = _group_description(source)
    if stage == "ground_source_count":
        if not source:
            return "none" if "none" in options else "clarify"
        if group is None:
            count = f"count_{len(_source_references(source, scene_objects))}"
        else:
            count = "all" if group == ((), None) else "group"
        return count if count in options else "clarify"

    objects = {obj["object_id"]: obj for obj in scene_objects}
    if stage == "ground_source_member":
        return _group_member(group, context["candidate_object_id"], objects) if group else "clarify"
    reference = (
        target if stage == "ground_target"
        else _source_references(source, scene_objects)[context["source_index"]]
    )
    matches = [
        key
        for key, object_id in context["candidate_objects"].items()
        if reference in _aliases(objects[object_id])
    ]
    return matches[0] if len(matches) == 1 else "clarify"
