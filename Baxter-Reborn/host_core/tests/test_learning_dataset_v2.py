"""Run from host_core: python -m unittest discover -s tests -p test_learning_dataset_v2.py -v"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from learning.dataset_v2 import (collect_experiment_v2, load_v2_config,
                                 prepare_v2)


SPEC = {"joint_suffixes": ["s0", "s1", "e0", "e1", "w0", "w1", "w2"],
        "joint_lower": [-2.0] * 7, "joint_upper": [2.0] * 7, "limbs": ["left", "right"]}
CONFIG = {"schema_version": "2.0", "dataset": {
    "controller_input_filename": "controller_input.jsonl", "commands_filename": "commands.jsonl",
    "controller_config_filename": "controller_config.yaml", "output_directory": "unused",
    "experiments_directory": "unused", "limbs": ["left", "right"], "history_steps": 3,
    "joint_history_steps": 3, "maximum_history_gap_seconds": 0.8,
    "maximum_joint_history_gap_seconds": 0.8, "maximum_latest_command_age_seconds": 0.5,
    "maximum_source_timestamp_difference_seconds": 0.001, "minimum_confidence": 0.5,
    "require_accepted": True, "strict_joint_limits": True, "train_fraction": 0.7,
    "validation_fraction": 0.15, "test_fraction": 0.15, "purge_gap_seconds": 3.0,
    "random_seed": 42}, "features": {
        "use_hand_orientation": True, "include_elbow_angle": True,
        "include_segment_lengths": True, "include_confidence": True,
        "include_limb_one_hot": True, "include_history_age_seconds": True}}


def pose(index, limb="left", time=None):
    t = 100.0 + index * 0.1 if time is None else time
    return {"limb": limb, "timestamp": t, "source_timestamp": t - 0.4,
            "sequence_id": index, "source_sequence_id": index + 1000,
            "valid": True, "confidence": 0.99,
            "target": {"shoulder": [0, 0, 0], "elbow": [0, 0.2, -0.2],
                       "wrist": [0.15, 0.2, -0.4],
                       "hand_orientation": np.eye(3).tolist()}}


def command(p, desired=0.5, sent=0.2, hold=False, accepted=True):
    limb = p["limb"]
    suffixes = SPEC["joint_suffixes"]
    return {"limb": limb, "timestamp": p["timestamp"] + 0.04,
            "source_timestamp": p["source_timestamp"],
            "source_sequence_id": p["source_sequence_id"],
            "controller_input_sequence_id": None if hold else p["sequence_id"],
            "valid": True, "hold": hold,
            "controller_metadata": {"accepted": accepted, "fallback": not accepted},
            "desired_joint_positions": {f"{limb}_{suffix}": float(desired) for suffix in suffixes},
            "sent_joint_positions": {f"{limb}_{suffix}": float(sent) for suffix in suffixes}}


def write_log(folder, poses, commands):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "controller_input.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in poses), encoding="utf-8")
    (folder / "commands.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in commands), encoding="utf-8")
    robot = {"robot_model": {"joint_suffixes": SPEC["joint_suffixes"],
                             "number_of_joints": 7,
                             "joint_limits": {key: {"minimum": -2.0, "maximum": 2.0}
                                              for key in SPEC["joint_suffixes"]}}}
    (folder / "controller_config.yaml").write_text(yaml.safe_dump(robot), encoding="utf-8")


class DatasetV2Tests(unittest.TestCase):
    def test_previous_p3_not_current_p3_and_label_is_p2_residual(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = [pose(i) for i in range(7)]
            cs = [command(p, desired=0.9, sent=i / 10) for i, p in enumerate(ps)]
            write_log(Path(tmp), ps, cs)
            rows, info = collect_experiment_v2(Path(tmp), CONFIG, SPEC)
            row = next(r for r in rows if r["input_sequence_id"] == 3)
            self.assertEqual(row["x"].shape, (99,))
            self.assertEqual(row["p1_history_ids"], [1, 2, 3])
            self.assertEqual(row["p3_history_input_ids"], [0, 1, 2])
            self.assertTrue(np.allclose(row["p3_history"][:, 0], [0.0, 0.1, 0.2]))
            self.assertTrue(np.allclose(row["p3_ages"], [0.26, 0.16, 0.06], atol=1e-5))
            self.assertTrue(np.allclose(row["q_reference"], 0.2))
            self.assertTrue(np.allclose(row["y_absolute"], 0.9))
            self.assertTrue(np.allclose(row["y"], 0.7))
            self.assertEqual(info["matched_samples"], 4)

    def test_dual_arm_history_is_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            left = [pose(i, limb="left") for i in range(7)]
            right = [pose(i, limb="right") for i in range(7)]
            commands = [command(p, desired=0.5, sent=0.15) for p in left]
            commands += [command(p, desired=0.7, sent=-0.35) for p in right]
            write_log(Path(tmp), left + right, commands)
            rows, _ = collect_experiment_v2(Path(tmp), CONFIG, SPEC)
            self.assertEqual(sum(row["limb"] == "left" for row in rows), 4)
            self.assertEqual(sum(row["limb"] == "right" for row in rows), 4)
            for row in rows:
                expected = 0.15 if row["limb"] == "left" else -0.35
                self.assertTrue(np.allclose(row["p3_history"], expected))
                self.assertTrue(np.allclose(row["q_reference"], expected))

    def test_published_hold_is_a_valid_historical_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = [pose(i) for i in range(7)]
            cs = [command(p, sent=0.1 * i, hold=(i == 2)) for i, p in enumerate(ps)]
            write_log(Path(tmp), ps, cs)
            rows, info = collect_experiment_v2(Path(tmp), CONFIG, SPEC)
            r = next(row for row in rows if row["input_sequence_id"] == 3)
            self.assertEqual(r["p3_history_input_ids"], [0, 1, -1])
            self.assertTrue(np.allclose(r["q_reference"], 0.2))
            self.assertEqual(info["published_hold_commands"], 1)
            self.assertNotIn(2, [row["input_sequence_id"] for row in rows])

    def test_robot_command_must_precede_p1_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = [pose(i) for i in range(5)]
            cs = [command(p) for p in ps]
            cs[3]["timestamp"] = ps[3]["timestamp"] - 0.01
            write_log(Path(tmp), ps, cs)
            with self.assertRaisesRegex(ValueError, "recorded before its own P1"):
                collect_experiment_v2(Path(tmp), CONFIG, SPEC)

    def test_old_p3_history_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = [pose(i) for i in range(6)]
            cs = [command(p) for p in ps]
            for c in cs[3:]:
                c["timestamp"] += 0.6  # Recorded later; not yet available to later P1 frames.
            write_log(Path(tmp), ps, cs)
            rows, diagnostics = collect_experiment_v2(Path(tmp), CONFIG, SPEC)
            self.assertEqual([r["input_sequence_id"] for r in rows], [3, 4, 5])
            # At index 5, last command age is 0.26 seconds (still fresh).
            config = copy.deepcopy(CONFIG)
            config["dataset"]["maximum_latest_command_age_seconds"] = 0.15
            rows, diagnostics = collect_experiment_v2(Path(tmp), config, SPEC)
            self.assertEqual([r["input_sequence_id"] for r in rows], [3])
            self.assertEqual(diagnostics["stale_p3_history"], 2)

    def test_fallback_p3_command_remains_historical_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = [pose(i) for i in range(6)]
            cs = [command(p, desired=0.8, sent=i * 0.1, accepted=(i != 2))
                  for i, p in enumerate(ps)]
            write_log(Path(tmp), ps, cs)
            rows, diagnostics = collect_experiment_v2(Path(tmp), CONFIG, SPEC)
            r = next(row for row in rows if row["input_sequence_id"] == 3)
            self.assertTrue(np.allclose(r["q_reference"], 0.2))
            self.assertEqual(diagnostics["skipped_not_accepted_p2"], 1)

    def test_save_splits_and_training_only_normalisation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ps = [pose(i) for i in range(1000)]
            cs = [command(p, desired=0.4 + 0.001 * i, sent=0.2 + 0.001 * i) for i, p in enumerate(ps)]
            experiment = Path(tmp) / "run1"
            write_log(experiment, ps, cs)
            cfg = copy.deepcopy(CONFIG)
            cfg["dataset"]["output_directory"] = str(Path(tmp) / "v2")
            meta = prepare_v2(cfg, [experiment])
            self.assertEqual(meta["feature_dim"], 99)
            self.assertEqual(meta["target_dim"], 7)
            self.assertTrue(all(meta["samples_per_split"].values()))
            with np.load(Path(tmp) / "v2" / "train.npz") as data:
                self.assertEqual(data["x"].shape[1], 99)
                self.assertEqual(data["p3_history"].shape[1:], (3, 7))
                self.assertTrue(np.allclose(data["q_reference"] + data["y"], data["y_absolute"], atol=1e-6))
                with np.load(Path(tmp) / "v2" / "normalisation.npz") as stats:
                    self.assertTrue(np.allclose(stats["x_mean"], data["x"].mean(0)))
            self.assertTrue((Path(tmp) / "v2" / "metadata.json").is_file())

    def test_config_refuses_unsafe_purge(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(CONFIG)
            cfg["dataset"]["purge_gap_seconds"] = 0.1
            path = Path(tmp) / "learning_v2.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "history lookback"):
                load_v2_config(path)


if __name__ == "__main__":
    unittest.main()
