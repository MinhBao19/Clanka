"""Build a causal history-conditioned P1/P3 -> OCRA P2 residual dataset.

Run from host_core:
    python -m learning.dataset_v2 --config config/learning_v2.yaml \
        --experiment data/experiments/<id>

Only P3 records logged as successfully published are historical inputs.
The current matched command supplies the P2 label, NEVER the current P3 input.
No live robot commands are issued by this module.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path

import numpy as np
import yaml

from learning.common import (extract_p2_target, load_robot_spec, make_history,
                             read_jsonl, require_finite, write_json)
from learning.dataset import split_rows


def load_v2_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or str(config.get("schema_version")) != "2.0":
        raise ValueError("V2 dataset requires schema_version '2.0'")
    for name in ("dataset", "features"):
        if not isinstance(config.get(name), dict):
            raise ValueError(f"Missing V2 configuration section: {name}")
    c = config["dataset"]
    required = ("experiments_directory", "output_directory", "controller_input_filename",
                "commands_filename", "controller_config_filename", "limbs", "history_steps",
                "joint_history_steps", "maximum_history_gap_seconds",
                "maximum_joint_history_gap_seconds", "maximum_latest_command_age_seconds",
                "maximum_source_timestamp_difference_seconds", "minimum_confidence",
                "require_accepted", "strict_joint_limits", "train_fraction",
                "validation_fraction", "test_fraction", "purge_gap_seconds", "random_seed")
    for key in required:
        if key not in c:
            raise ValueError(f"Missing V2 dataset setting: {key}")
    if int(c["history_steps"]) < 1 or int(c["joint_history_steps"]) < 1:
        raise ValueError("History lengths must be positive")
    for key in ("maximum_history_gap_seconds", "maximum_joint_history_gap_seconds",
                "maximum_latest_command_age_seconds", "purge_gap_seconds"):
        if not np.isfinite(float(c[key])) or float(c[key]) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    # Purging either side of a split boundary protects overlapping histories.
    # Conservative upper bound for both possible input lookback intervals.
    lookback = max((int(c["history_steps"]) - 1) * float(c["maximum_history_gap_seconds"]),
                   (int(c["joint_history_steps"]) - 1) * float(c["maximum_joint_history_gap_seconds"])
                   + float(c["maximum_latest_command_age_seconds"]))
    if float(c["purge_gap_seconds"]) < lookback:
        raise ValueError(f"purge_gap_seconds must be >= history lookback ({lookback:.3f}s)")
    return config


def _record_time(record: dict, name: str) -> float:
    if "timestamp" not in record:
        raise ValueError(f"Missing recorder timestamp on {name}; cannot causally align P3")
    value = float(record["timestamp"])
    if not np.isfinite(value):
        raise ValueError(f"Invalid recorder timestamp on {name}")
    return value


def _sent_vector(command: dict, spec: dict) -> np.ndarray:
    limb = command["limb"]
    sent = command["sent_joint_positions"]
    values = [sent[f"{limb}_{suffix}"] for suffix in spec["joint_suffixes"]]
    return require_finite(values, (len(spec["joint_suffixes"]),), "P3 sent joints").astype(np.float32)


def _check_limits(q: np.ndarray, spec: dict, label: str):
    lower = np.asarray(spec["joint_lower"], dtype=float)
    upper = np.asarray(spec["joint_upper"], dtype=float)
    if np.any(q < lower - 1e-4) or np.any(q > upper + 1e-4):
        raise ValueError(f"{label} outside Baxter joint position limits")


def collect_experiment_v2(directory: Path, config: dict, spec: dict):
    """Construct samples with strictly earlier P3 commands for each P1 frame.

    P1 is joined to P2 by the exact (limb, controller_input_sequence_id)
    key. P3 histories instead use recorder wall-clock timestamps, not
    source timestamps (which differ for hold commands).
    """
    c = config["dataset"]
    poses = list(read_jsonl(directory / c["controller_input_filename"]))
    commands = list(read_jsonl(directory / c["commands_filename"]))
    counts = Counter()
    poses_by_key = {}
    for pose in poses:
        if pose.get("limb") not in spec["limbs"]:
            continue
        _record_time(pose, "P1")
        key = (pose["limb"], pose["sequence_id"])
        if key in poses_by_key:
            raise ValueError(f"Duplicate P1 key: {key}")
        poses_by_key[key] = pose

    labels = {}
    previous_commands = {limb: [] for limb in spec["limbs"]}
    for command in commands:
        limb = command.get("limb")
        if limb not in previous_commands:
            continue
        timestamp = _record_time(command, "P3 command")
        if command.get("valid") is not True:
            counts["invalid_p3_commands"] += 1
            continue
        # The recorder writes a command only after a successful publish.
        # Hold and fallback commands also change the controller reference.
        try:
            q_sent = _sent_vector(command, spec)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed published P3 command for {limb} at {timestamp}") from exc
        if c["strict_joint_limits"]:
            _check_limits(q_sent, spec, "P3")
        previous_commands[limb].append((timestamp, q_sent, command))
        if command.get("hold"):
            counts["published_hold_commands"] += 1
            continue
        if c["require_accepted"] and (
            command.get("controller_metadata", {}).get("accepted") is not True
            or command.get("controller_metadata", {}).get("fallback") is True
        ):
            counts["skipped_not_accepted_p2"] += 1
            continue
        key = (limb, command.get("controller_input_sequence_id"))
        pose = poses_by_key.get(key)
        if pose is None:
            counts["unmatched_p2_commands"] += 1
            continue
        if command.get("source_sequence_id") != pose.get("source_sequence_id"):
            raise ValueError(f"P1/P2 source sequence mismatch at {directory} / {key}")
        if abs(float(command["source_timestamp"]) - float(pose["source_timestamp"])) > float(
                c["maximum_source_timestamp_difference_seconds"]):
            raise ValueError(f"P1/P2 source timestamp mismatch at {directory} / {key}")
        if timestamp <= _record_time(pose, "matched P1"):
            raise ValueError(f"P2 command was recorded before its own P1 at {directory} / {key}")
        if key in labels:
            raise ValueError(f"Duplicate accepted P2 command at {directory} / {key}")
        target = extract_p2_target(command, spec)
        if c["strict_joint_limits"]:
            _check_limits(target, spec, "P2")
        labels[key] = target

    rows = []
    for limb in spec["limbs"]:
        limb_poses = sorted((p for p in poses if p.get("limb") == limb),
                            key=lambda p: _record_time(p, "P1"))
        # Strictly increasing recorded command time: same-time events cannot
        # be ordered safely without a global event counter.
        limb_commands = sorted(previous_commands[limb], key=lambda item: item[0])
        for previous, current in zip(limb_commands, limb_commands[1:]):
            if current[0] <= previous[0]:
                raise ValueError(f"Ambiguous or duplicated P3 timestamp for {limb}")
        pose_history = deque(maxlen=int(c["history_steps"]))
        robot_history = deque(maxlen=int(c["joint_history_steps"]))
        last_pose_source_time = None
        last_pose_log_time = None
        command_index = 0
        for pose in limb_poses:
            pose_time = _record_time(pose, "P1")
            source_time = float(pose["source_timestamp"])
            if last_pose_log_time is not None and pose_time <= last_pose_log_time:
                raise ValueError(f"Duplicated/non-monotonic P1 recorder timestamps for {limb}")
            # Advance P3 only up to BEFORE the P1 event. The current sample's
            # P3 command cannot enter its own features, even if P2 is accepted.
            while command_index < len(limb_commands) and limb_commands[command_index][0] < pose_time:
                command_time, sent, old_command = limb_commands[command_index]
                if robot_history and command_time - robot_history[-1][0] > float(
                        c["maximum_joint_history_gap_seconds"]):
                    robot_history.clear()
                robot_history.append((command_time, sent, old_command))
                command_index += 1
            if (last_pose_source_time is not None and
                    (source_time <= last_pose_source_time or
                     source_time - last_pose_source_time > float(c["maximum_history_gap_seconds"]))):
                pose_history.clear()
            last_pose_source_time = source_time
            last_pose_log_time = pose_time
            if pose.get("valid") is not True or float(pose.get("confidence", -1)) < float(c["minimum_confidence"]):
                pose_history.clear()
                counts["invalid_or_low_confidence_p1"] += 1
                continue
            pose_history.append(pose)
            key = (limb, pose["sequence_id"])
            if key not in labels:
                continue
            if len(pose_history) < int(c["history_steps"]):
                counts["insufficient_p1_history"] += 1
                continue
            if len(robot_history) < int(c["joint_history_steps"]):
                counts["insufficient_p3_history"] += 1
                continue
            latest_age = pose_time - robot_history[-1][0]
            if latest_age <= 0 or latest_age > float(c["maximum_latest_command_age_seconds"]):
                counts["stale_p3_history"] += 1
                continue
            # Check the entire selected P3 window, not just the latest event.
            selected = list(robot_history)
            command_times = np.asarray([item[0] for item in selected], dtype=np.float64)
            if np.any(np.diff(command_times) > float(c["maximum_joint_history_gap_seconds"])):
                counts["gapped_p3_history"] += 1
                continue
            # Reject a command from this frame or an out-of-order future frame.
            # Hold commands have a null controller_input_sequence_id.
            previous_ids = [item[2].get("controller_input_sequence_id") for item in selected]
            if any(value is not None and int(value) >= int(pose["sequence_id"]) for value in previous_ids):
                counts["noncausal_p3_sequence"] += 1
                continue
            try:
                human = make_history(list(pose_history), config)
            except (KeyError, ValueError, TypeError):
                pose_history.clear()
                counts["invalid_human_features"] += 1
                continue
            robot = np.stack([item[1] for item in selected]).astype(np.float32)
            ages = (pose_time - command_times).astype(np.float32)
            if np.any(ages <= 0):
                raise ValueError("P3 history contains a non-past command")
            reference = robot[-1].copy()
            absolute = labels[key].copy()
            delta = absolute - reference
            features = np.concatenate([human, robot.reshape(-1), ages]).astype(np.float32)
            rows.append({"x": features, "y": delta, "y_absolute": absolute,
                         "q_reference": reference, "p3_history": robot, "p3_ages": ages,
                         "time": pose_time, "limb": limb, "experiment": directory.name,
                         "source_sequence_id": int(pose["source_sequence_id"]),
                         "input_sequence_id": int(pose["sequence_id"]),
                         "p1_history_ids": [int(item["sequence_id"]) for item in pose_history],
                         "p3_history_input_ids": [-1 if i is None else int(i) for i in previous_ids]})
            counts["matched_samples"] += 1
    return rows, dict(counts)


def save_v2_dataset(partitions: dict, config: dict, spec: dict, method: str, diagnostics: dict) -> dict:
    root = Path(config["dataset"]["output_directory"])
    root.mkdir(parents=True, exist_ok=True)
    fields = ("x", "y", "y_absolute", "q_reference", "p3_history", "p3_ages")
    feature_dim = len(partitions["train"][0]["x"])
    for name, rows in partitions.items():
        for row in rows:
            if len(row["x"]) != feature_dim:
                raise ValueError("Inconsistent V2 feature dimensions")
        arrays = {field: np.stack([row[field] for row in rows]).astype(np.float32) for field in fields}
        arrays.update(time=np.asarray([r["time"] for r in rows], dtype=np.float64),
                      limb=np.asarray([r["limb"] for r in rows]),
                      experiment=np.asarray([r["experiment"] for r in rows]),
                      input_sequence_id=np.asarray([r["input_sequence_id"] for r in rows], dtype=np.int64),
                      source_sequence_id=np.asarray([r["source_sequence_id"] for r in rows], dtype=np.int64),
                      p1_history_ids=np.asarray([r["p1_history_ids"] for r in rows], dtype=np.int64),
                      p3_history_input_ids=np.asarray([r["p3_history_input_ids"] for r in rows], dtype=np.int64))
        np.savez_compressed(root / f"{name}.npz", **arrays)
    with np.load(root / "train.npz") as train:
        x_mean, x_std = train["x"].mean(0), train["x"].std(0)
        y_mean, y_std = train["y"].mean(0), train["y"].std(0)
    np.savez_compressed(root / "normalisation.npz", x_mean=x_mean, x_std=np.maximum(x_std, 1e-5),
                        y_mean=y_mean, y_std=np.maximum(y_std, 1e-5))
    metadata = {"schema_version": "2.0", "task": "Historical P1 + prior published P3 -> OCRA P2 residual",
                "target_definition": "y = current P2 desired_joint_positions - previous published P3",
                "feature_layout": "flattened P1 history, flattened P3 history, P3 command age in seconds",
                "feature_dim": feature_dim, "target_dim": len(spec["joint_suffixes"]),
                "joint_spec": spec, "split_method": method,
                "history_steps": config["dataset"]["history_steps"],
                "joint_history_steps": config["dataset"]["joint_history_steps"],
                "features": config["features"],
                "counts": diagnostics,
                "samples_per_split": {name: len(rows) for name, rows in partitions.items()},
                "source_experiments": sorted(set(r["experiment"] for rows in partitions.values() for r in rows)),
                "limitations": ["P3 is a published command, NOT P4 measured robot state.",
                                "Offline dataset uses teacher-forced historical P3, NOT recursive ML rollouts.",
                                "P2 residuals are desired targets; they may exceed safe per-cycle command steps."]}
    write_json(root / "metadata.json", metadata)
    return metadata


def prepare_v2(config: dict, experiments: list[Path]) -> dict:
    groups = {}
    reference_spec = None
    diagnostics = {}
    for directory in experiments:
        if directory.name in groups:
            raise ValueError(f"Duplicate experiment name: {directory.name}")
        spec = load_robot_spec(directory / config["dataset"]["controller_config_filename"],
                               list(config["dataset"]["limbs"]))
        if reference_spec is not None and spec != reference_spec:
            raise ValueError("Incompatible robot joint specifications across experiments")
        reference_spec = spec
        rows, info = collect_experiment_v2(directory, config, spec)
        groups[directory.name] = rows
        diagnostics[directory.name] = info
        print(f"{directory.name}: {len(rows)} V2 samples, limbs="
              + str(dict(Counter(r["limb"] for r in rows))) + f"; diagnostics={info}")
    partitions, method = split_rows(groups, config)
    result = save_v2_dataset(partitions, config, reference_spec, method, diagnostics)
    print(f"V2 dataset: {config['dataset']['output_directory']}")
    print(f"Dimensions: x={result['feature_dim']}, residual y={result['target_dim']}")
    print(f"Splits: {result['samples_per_split']} ({method})")
    if len(experiments) < 3:
        print("CAUTION: no independent-experiment generalisation established")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--experiment", action="append", help="Experiment directory (repeatable)")
    parser.add_argument("--all-experiments", action="store_true")
    args = parser.parse_args()
    config = load_v2_config(args.config)
    if bool(args.experiment) == bool(args.all_experiments):
        parser.error("Specify --experiment or --all-experiments, not both")
    if args.all_experiments:
        root = Path(config["dataset"]["experiments_directory"])
        needed = [config["dataset"][name] for name in ("controller_input_filename", "commands_filename",
                                                        "controller_config_filename")]
        experiments = [p for p in sorted(root.iterdir()) if p.is_dir() and all((p / f).is_file() for f in needed)]
    else:
        experiments = [Path(p) for p in args.experiment]
    if not experiments:
        raise ValueError("No suitable experiments found")
    prepare_v2(config, experiments)


if __name__ == "__main__":
    main()
