"""Build leak-resistant P1 -> OCRA P2 supervised datasets.

Run from host_core:
    python -m learning.dataset --config config/learning.yaml --experiment data/experiments/<id>

The join uses (limb, controller_input_sequence_id) and verifies original
MediaPipe source sequence/timestamp. P3 sent_joint_positions are NEVER labels.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

from learning.common import (extract_p2_target, load_config, load_robot_spec,
                             make_history, read_jsonl, write_json)


def collect_experiment(directory: Path, config: dict, spec: dict):
    settings = config["dataset"]
    poses = list(read_jsonl(directory / settings["controller_input_filename"]))
    commands = list(read_jsonl(directory / settings["commands_filename"]))
    poses_by_key = {}
    for pose in poses:
        key = (pose.get("limb"), pose.get("sequence_id"))
        if key in poses_by_key:
            raise ValueError(f"Duplicate P1 key {key} in {directory}")
        poses_by_key[key] = pose

    labels_by_key = {}
    counts = collections.Counter()
    for command in commands:
        if command.get("limb") not in spec["limbs"]:
            continue
        if command.get("hold") or not command.get("valid"):
            counts["skipped_hold_or_invalid_command"] += 1
            continue
        if settings["require_accepted"] and (
            command.get("controller_metadata", {}).get("accepted") is not True
            or command.get("controller_metadata", {}).get("fallback") is True
        ):
            counts["skipped_not_accepted"] += 1
            continue
        key = (command["limb"], command.get("controller_input_sequence_id"))
        if key[1] is None or key not in poses_by_key:
            counts["unmatched_command"] += 1
            continue
        pose = poses_by_key[key]
        if command.get("source_sequence_id") != pose.get("source_sequence_id"):
            raise ValueError(f"Source sequence mismatch at {directory} / {key}")
        if abs(float(command["source_timestamp"]) - float(pose["source_timestamp"])) > float(
            settings["maximum_source_timestamp_difference_seconds"]
        ):
            raise ValueError(f"Source timestamp mismatch at {directory} / {key}")
        if key in labels_by_key:
            raise ValueError(f"Duplicate accepted OCRA output at {directory} / {key}")
        target = extract_p2_target(command, spec)
        lower = np.asarray(spec["joint_lower"])
        upper = np.asarray(spec["joint_upper"])
        if settings["strict_joint_limits"] and (np.any(target < lower - 1e-4) or np.any(target > upper + 1e-4)):
            raise ValueError(f"OCRA target outside joint limits at {directory} / {key}")
        labels_by_key[key] = target

    result = []
    for limb in spec["limbs"]:
        limb_poses = sorted((p for p in poses if p.get("limb") == limb), key=lambda p: float(p["source_timestamp"]))
        history = collections.deque(maxlen=int(settings["history_steps"]))
        previous_time = None
        for pose in limb_poses:
            time = float(pose["source_timestamp"])
            gap = float(settings["maximum_history_gap_seconds"])
            if previous_time is not None and (time <= previous_time or time - previous_time > gap):
                history.clear()
            previous_time = time
            if pose.get("valid") is not True or float(pose.get("confidence", -1)) < float(settings["minimum_confidence"]):
                history.clear()
                counts["invalid_or_low_confidence_p1"] += 1
                continue
            history.append(pose)
            key = (limb, pose["sequence_id"])
            if key not in labels_by_key:
                continue
            if len(history) != int(settings["history_steps"]):
                counts["insufficient_history"] += 1
                continue
            try:
                features = make_history(list(history), config)
            except (KeyError, TypeError, ValueError) as exc:
                counts["invalid_geometry_or_features"] += 1
                history.clear()
                continue
            result.append({"x": features, "y": labels_by_key[key], "time": float(pose["timestamp"]),
                           "limb": limb, "source_sequence_id": int(pose["source_sequence_id"]),
                           "input_sequence_id": int(pose["sequence_id"]), "experiment": directory.name})
            counts["matched_samples"] += 1
    return result, dict(counts)


def split_rows(groups: dict[str, list[dict]], config: dict):
    """Split by entire experiment when >=3; otherwise purge chronological boundaries."""
    c = config["dataset"]
    fractions = np.array([c["train_fraction"], c["validation_fraction"], c["test_fraction"]], dtype=float)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Split fractions must be positive and sum to one")
    partitions = {"train": [], "validation": [], "test": []}
    names = sorted(groups)
    if len(names) >= 3:
        generator = np.random.default_rng(int(c["random_seed"]))
        generator.shuffle(names)
        counts = [max(1, int(round(len(names) * x))) for x in fractions[:2]]
        if sum(counts) >= len(names):
            counts = [len(names) - 2, 1]
        assignments = {"train": names[:counts[0]],
                       "validation": names[counts[0]:sum(counts)],
                       "test": names[sum(counts):]}
        for name, selected in assignments.items():
            for experiment in selected:
                partitions[name].extend(groups[experiment])
        split_method = "independent_experiments"
    else:
        for experiment in names:
            rows = sorted(groups[experiment], key=lambda row: row["time"])
            if len(rows) < 30:
                raise ValueError(f"Not enough samples in {experiment}: {len(rows)}")
            n = len(rows)
            first = int(n * fractions[0])
            second = int(n * (fractions[0] + fractions[1]))
            boundary1 = (rows[first - 1]["time"] + rows[first]["time"]) / 2
            boundary2 = (rows[second - 1]["time"] + rows[second]["time"]) / 2
            purge = float(c["purge_gap_seconds"])
            for row in rows:
                time = row["time"]
                # Histories can include past frames within a split; the purge
                # prevents their overlap across the chronological boundaries.
                if time < boundary1 - purge:
                    partitions["train"].append(row)
                elif boundary1 + purge < time < boundary2 - purge:
                    partitions["validation"].append(row)
                elif time > boundary2 + purge:
                    partitions["test"].append(row)
        split_method = "chronological_with_purge_one_or_two_experiments"
    for name, rows in partitions.items():
        if not rows:
            raise ValueError(f"Empty {name} partition: collect longer or more diverse experiments")
    return partitions, split_method


def save_dataset(partitions, config, spec, output_dir, split_method, counts):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_dim = len(partitions["train"][0]["x"])
    target_dim = len(partitions["train"][0]["y"])
    for name, rows in partitions.items():
        x = np.stack([r["x"] for r in rows]).astype(np.float32)
        y = np.stack([r["y"] for r in rows]).astype(np.float32)
        if x.shape[1] != feature_dim or y.shape[1] != target_dim:
            raise ValueError("Inconsistent feature or target dimensions")
        np.savez_compressed(output_dir / f"{name}.npz", x=x, y=y,
                            limb=np.asarray([r["limb"] for r in rows]),
                            time=np.asarray([r["time"] for r in rows], dtype=np.float64),
                            experiment=np.asarray([r["experiment"] for r in rows]),
                            source_sequence_id=np.asarray([r["source_sequence_id"] for r in rows], dtype=np.int64))
    train = np.load(output_dir / "train.npz")
    x_mean = train["x"].mean(axis=0)
    x_std = train["x"].std(axis=0)
    y_mean = train["y"].mean(axis=0)
    y_std = train["y"].std(axis=0)
    x_std = np.maximum(x_std, 1e-5)
    y_std = np.maximum(y_std, 1e-5)
    np.savez_compressed(output_dir / "normalisation.npz", x_mean=x_mean, x_std=x_std,
                        y_mean=y_mean, y_std=y_std)
    metadata = {"schema_version": "1.0", "task": "P1 human pose -> P2 OCRA desired joint positions",
                "target_field": "commands.jsonl:desired_joint_positions", "feature_dim": feature_dim,
                "target_dim": target_dim, "joint_spec": spec, "split_method": split_method,
                "counts": counts, "samples_per_split": {name: len(rows) for name, rows in partitions.items()},
                "source_experiments": sorted(set(r["experiment"] for rows in partitions.values() for r in rows)),
                "history_steps": config["dataset"]["history_steps"],
                "features": config["features"], "maximum_history_gap_seconds": config["dataset"]["maximum_history_gap_seconds"]}
    write_json(output_dir / "metadata.json", metadata)
    return metadata


def prepare(config: dict, experiments: list[Path]) -> dict:
    limbs = list(config["dataset"]["limbs"])
    groups = {}
    reference_spec = None
    diagnostics = {}
    for directory in experiments:
        spec = load_robot_spec(directory / config["dataset"]["controller_config_filename"], limbs)
        if reference_spec is not None and spec != reference_spec:
            raise ValueError("Incompatible robot joint specifications across experiments")
        reference_spec = spec
        rows, info = collect_experiment(directory, config, spec)
        groups[directory.name] = rows
        diagnostics[directory.name] = info
        print(f"{directory.name}: {len(rows)} matched P1->P2 training samples, per limb: "
              + str(dict(collections.Counter(r["limb"] for r in rows))))
    partitions, method = split_rows(groups, config)
    metadata = save_dataset(partitions, config, reference_spec,
                            config["dataset"]["output_directory"], method, diagnostics)
    for name, count in metadata["samples_per_split"].items():
        print(f"{name}: {count} samples")
    print(f"Split method: {method}")
    print("IMPORTANT: one experiment supports only within-recording validation, not independent generalisation.") if len(experiments) < 3 else None
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--experiment", action="append", help="Experiment directory (can be repeated)")
    parser.add_argument("--all-experiments", action="store_true", help="Use all experiments with P1/P2/config files")
    args = parser.parse_args()
    config = load_config(args.config)
    if bool(args.experiment) == bool(args.all_experiments):
        parser.error("Specify --experiment (one or more) OR --all-experiments")
    if args.all_experiments:
        root = Path(config["dataset"]["experiments_directory"])
        needed = [config["dataset"][key] for key in ("controller_input_filename", "commands_filename", "controller_config_filename")]
        experiments = [p for p in sorted(root.iterdir()) if p.is_dir() and all((p / f).is_file() for f in needed)]
    else:
        experiments = [Path(item) for item in args.experiment]
    if not experiments:
        raise ValueError("No experiments found")
    prepare(config, experiments)


if __name__ == "__main__":
    main()
