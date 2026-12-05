"""Deterministic decision substitute for the simulator and offline tests."""

import re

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
TRASH_NAMES = {("trash",), ("rubbish",), ("garbage",), ("waste",)}
BIN_NAMES = {
    ("bin",), ("trash", "bin"), ("trash", "can"), ("garbage", "bin"),
    ("garbage", "can"), ("waste", "bin"), ("rubbish", "bin"),
}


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


def _parse_command(
    command: str, objects: list[dict]
) -> tuple[str, list[tuple[str, ...]], tuple[str, ...]] | None:
    command = re.sub(r"^please\s+", "", command.strip(), flags=re.IGNORECASE)
    for relation, pattern in COMMANDS:
        if match := pattern.fullmatch(command):
            source, target = match.groups()
            return relation, _source_references(source, objects), _noun_phrase(target)
    return None


def offline_choose(context: dict, question: str, options: dict[str, str]) -> str:
    stage = context["stage"]
    if stage == "next_action":
        # The planner lists the remaining sources in the command's order.
        return next(iter(context["candidate_actions"]))

    scene_objects = context["scene"]["objects"]
    parsed = _parse_command(context["command"], scene_objects)
    if parsed is None:
        return "unsupported" if stage == "ground_intent" else "clarify"

    relation, sources, target = parsed
    if stage == "ground_intent":
        return relation if relation in options else "unsupported"
    if stage == "ground_source_count":
        count = f"count_{len(sources)}"
        return count if count in options else "clarify"

    reference = target if stage == "ground_target" else sources[context["source_index"]]
    objects = {obj["object_id"]: obj for obj in scene_objects}
    matches = [
        key
        for key, object_id in context["candidate_objects"].items()
        if reference in _aliases(objects[object_id])
    ]
    return matches[0] if len(matches) == 1 else "clarify"
