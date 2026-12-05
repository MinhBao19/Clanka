"""Shared configuration, feature extraction, and JSONL parsing."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or config.get("schema_version") != "1.0":
        raise ValueError("Expected learning configuration schema_version 1.0")
    for name in ("dataset", "features", "model", "training", "evaluation", "inference"):
        if name not in config or not isinstance(config[name], dict):
            raise ValueError(f"Missing required configuration section: {name}")
    return config


def read_jsonl(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require_finite(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape {shape} with finite values")
    return array


def extract_p1_features(record: dict, config: dict) -> np.ndarray:
    """Extract one P1 frame, NOT raw 33-point MediaPipe landmarks.

    No access to OCRA labels, P3 commands, or P4 measured joints is needed.
    """
    if record.get("valid") is not True:
        raise ValueError("P1 pose is not valid")
    limb = record["limb"]
    if limb not in ("left", "right"):
        raise ValueError(f"Unsupported limb: {limb}")
    pose = record["target"]
    shoulder = require_finite(pose["shoulder"], (3,), "shoulder")
    elbow = require_finite(pose["elbow"], (3,), "elbow")
    wrist = require_finite(pose["wrist"], (3,), "wrist")
    features = [shoulder, elbow, wrist]
    options = config["features"]
    if options["use_hand_orientation"]:
        orientation = require_finite(pose["hand_orientation"], (3, 3), "hand_orientation")
        features.append(orientation.reshape(-1))
    upper = shoulder - elbow
    lower = wrist - elbow
    upper_length = float(np.linalg.norm(upper))
    lower_length = float(np.linalg.norm(lower))
    if upper_length < 1e-8 or lower_length < 1e-8:
        raise ValueError("Degenerate arm geometry")
    if options["include_elbow_angle"]:
        cosine = float(np.dot(upper, lower) / (upper_length * lower_length))
        features.append(np.array([math.acos(float(np.clip(cosine, -1.0, 1.0)))], dtype=np.float64))
    if options["include_segment_lengths"]:
        features.append(np.array([upper_length, lower_length], dtype=np.float64))
    if options["include_confidence"]:
        confidence = float(record["confidence"])
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Invalid confidence")
        features.append(np.array([confidence], dtype=np.float64))
    if options["include_limb_one_hot"]:
        features.append(np.array([1.0, 0.0] if limb == "left" else [0.0, 1.0]))
    return np.concatenate(features).astype(np.float32)


def make_history(records: list[dict], config: dict) -> np.ndarray:
    """Flatten a causal oldest-to-newest input window, with optional ages."""
    count = int(config["dataset"]["history_steps"])
    if len(records) != count:
        raise ValueError(f"Expected exactly {count} P1 frames")
    timestamps = np.array([float(row["source_timestamp"]) for row in records])
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Non-monotonic P1 source timestamps")
    if np.any(np.diff(timestamps) > float(config["dataset"]["maximum_history_gap_seconds"])):
        raise ValueError("Gap in P1 history")
    if len({row["limb"] for row in records}) != 1:
        raise ValueError("Input history crosses limbs")
    output = []
    for row, timestamp in zip(records, timestamps):
        vector = extract_p1_features(row, config)
        if config["features"]["include_history_age_seconds"]:
            vector = np.concatenate([vector, np.array([timestamps[-1] - timestamp], dtype=np.float32)])
        output.append(vector)
    return np.concatenate(output).astype(np.float32)


def load_robot_spec(path: str | Path, limbs: list[str]) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        source = yaml.safe_load(stream)
    robot = source["robot_model"]
    suffixes = list(robot["joint_suffixes"])
    if len(suffixes) != int(robot["number_of_joints"]):
        raise ValueError("Joint suffix count does not match number_of_joints")
    lower = np.array([robot["joint_limits"][name]["minimum"] for name in suffixes], dtype=float)
    upper = np.array([robot["joint_limits"][name]["maximum"] for name in suffixes], dtype=float)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower >= upper):
        raise ValueError("Invalid robot joint limits")
    return {"joint_suffixes": suffixes, "joint_lower": lower.tolist(),
            "joint_upper": upper.tolist(), "limbs": limbs}


def extract_p2_target(command: dict, spec: dict) -> np.ndarray:
    limb = command["limb"]
    values = command["desired_joint_positions"]
    ordered = [values[f"{limb}_{suffix}"] for suffix in spec["joint_suffixes"]]
    return require_finite(ordered, (len(spec["joint_suffixes"]),), "P2 desired joint positions").astype(np.float32)
