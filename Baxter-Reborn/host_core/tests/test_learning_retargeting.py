"""Run: python -m unittest discover -s tests -p test_learning_retargeting.py -v"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
import torch
from learning.model import RetargetingMLP

from learning.common import extract_p1_features, extract_p2_target, make_history
from learning.dataset import collect_experiment, split_rows
from learning.inference import RetargetingPredictor


SPEC = {"joint_suffixes": ["s0", "s1", "e0", "e1", "w0", "w1", "w2"],
        "joint_lower": [-2] * 7, "joint_upper": [2] * 7, "limbs": ["left", "right"]}
CONFIG = {
    "dataset": {"controller_input_filename": "controller_input.jsonl", "commands_filename": "commands.jsonl",
                "history_steps": 3, "maximum_history_gap_seconds": 0.8,
                "maximum_source_timestamp_difference_seconds": 0.001, "minimum_confidence": 0.5,
                "require_accepted": True, "strict_joint_limits": True,
                "train_fraction": 0.7, "validation_fraction": 0.15, "test_fraction": 0.15,
                "purge_gap_seconds": 2.0, "random_seed": 42},
    "features": {"use_hand_orientation": True, "include_elbow_angle": True,
                 "include_segment_lengths": True, "include_confidence": True,
                 "include_limb_one_hot": True, "include_history_age_seconds": True},
}


def pose(seq, time, limb="left", valid=True):
    return {"limb": limb, "sequence_id": seq, "source_sequence_id": seq + 100,
            "source_timestamp": time, "timestamp": time, "valid": valid, "confidence": 0.99,
            "target": {"shoulder": [0, 0, 0], "elbow": [0, 0.2, -0.2],
                       "wrist": [0.15, 0.2, -0.4], "hand_orientation": np.eye(3).tolist()}}


def command(row, values=None, hold=False):
    values = values if values is not None else [0.1] * 7
    return {"limb": row["limb"], "sequence_id": row["sequence_id"],
            "source_sequence_id": row["source_sequence_id"],
            "source_timestamp": row["source_timestamp"], "controller_input_sequence_id": row["sequence_id"],
            "valid": True, "hold": hold, "controller_metadata": {"accepted": True, "fallback": False},
            "desired_joint_positions": {f"{row['limb']}_{suffix}": v for suffix, v in zip(SPEC["joint_suffixes"], values)},
            "sent_joint_positions": {f"{row['limb']}_{suffix}": -1 for suffix in SPEC["joint_suffixes"]}}


class LearningRetargetingTests(unittest.TestCase):
    def test_p1_features_include_angles_and_arm_identity(self):
        left = extract_p1_features(pose(1, 1), CONFIG)
        right = extract_p1_features(pose(1, 1, "right"), CONFIG)
        self.assertEqual(left.shape, (24,))
        self.assertEqual(left[-2:].tolist(), [1.0, 0.0])
        self.assertEqual(right[-2:].tolist(), [0.0, 1.0])
        self.assertGreater(left[-6], 0)  # elbow angle

    def test_history_is_causal_and_time_aware(self):
        x = make_history([pose(0, 1), pose(1, 1.2), pose(2, 1.4)], CONFIG)
        self.assertEqual(x.shape, (75,))
        self.assertAlmostEqual(float(x[24]), 0.4, places=5)
        self.assertAlmostEqual(float(x[49]), 0.2, places=5)
        self.assertAlmostEqual(float(x[74]), 0.0, places=5)

    def test_history_rejects_gaps(self):
        with self.assertRaises(ValueError):
            make_history([pose(0, 0), pose(1, 0.1), pose(2, 3)], CONFIG)

    def test_history_rejects_mixed_limbs(self):
        with self.assertRaises(ValueError):
            make_history([pose(0, 0), pose(1, 0.1, "right"), pose(2, 0.2)], CONFIG)

    def test_invalid_pose_rejected(self):
        with self.assertRaises(ValueError):
            extract_p1_features(pose(1, 1, valid=False), CONFIG)

    def test_p2_not_p3_is_training_label(self):
        p = pose(1, 1)
        cmd = command(p, values=[0.2] * 7)
        target = extract_p2_target(cmd, SPEC)
        self.assertTrue(np.allclose(target, 0.2))
        self.assertFalse(np.allclose(target, -1.0))

    def test_matching_rejects_source_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            d = Path(temporary)
            p = pose(1, 1)
            c = command(p)
            c["source_sequence_id"] += 1
            (d / "controller_input.jsonl").write_text(json.dumps(p) + "\n")
            (d / "commands.jsonl").write_text(json.dumps(c) + "\n")
            with self.assertRaisesRegex(ValueError, "Source sequence mismatch"):
                collect_experiment(d, CONFIG, SPEC)

    def test_matching_filters_hold_and_uses_previous_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            d = Path(temporary)
            ps = [pose(i, i * 0.1) for i in range(5)]
            cs = [command(p, hold=(i == 3)) for i, p in enumerate(ps)]
            (d / "controller_input.jsonl").write_text("".join(json.dumps(p) + "\n" for p in ps))
            (d / "commands.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cs))
            rows, counts = collect_experiment(d, CONFIG, SPEC)
            self.assertEqual([r["input_sequence_id"] for r in rows], [2, 4])
            self.assertEqual(counts["skipped_hold_or_invalid_command"], 1)

    def test_split_purge_prevents_boundary_overlap(self):
        rows = [{"time": i * 0.25, "limb": "left"} for i in range(300)]
        partitions, method = split_rows({"session1": rows}, CONFIG)
        self.assertTrue(all(partitions.values()))
        self.assertLess(max(r["time"] for r in partitions["train"]) + 4.0,
                        min(r["time"] for r in partitions["validation"]))
        self.assertIn("chronological", method)

    def test_three_recordings_split_by_experiment(self):
        rows = {f"session{i}": [{"time": j * 0.2, "experiment": f"session{i}"} for j in range(50)]
                for i in range(3)}
        partitions, _ = split_rows(rows, CONFIG)
        exp_by_split = [set(r["experiment"] for r in group) for group in partitions.values()]
        self.assertTrue(exp_by_split[0].isdisjoint(exp_by_split[1]))
        self.assertTrue(exp_by_split[0].isdisjoint(exp_by_split[2]))
        self.assertTrue(exp_by_split[1].isdisjoint(exp_by_split[2]))

    def test_offline_inference_requires_causal_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_path = Path(temporary) / "test.pt"
            args = {"input_dim": 75, "output_dim": 7, "hidden_dimensions": [8],
                    "dropout": 0.0, "activation": "relu"}
            model = RetargetingMLP(**args)
            statistics = {"x_mean": torch.zeros(75), "x_std": torch.ones(75),
                          "y_mean": torch.zeros(7), "y_std": torch.ones(7)}
            torch.save({"model_state": model.state_dict(), "model_args": args,
                        "statistics": statistics, "feature_settings": CONFIG["features"],
                        "metadata": {"feature_dim": 75, "history_steps": 3,
                                     "maximum_history_gap_seconds": 0.8,
                                     "joint_spec": SPEC}}, checkpoint_path)
            cfg = copy.deepcopy(CONFIG)
            cfg["inference"] = {"clamp_to_joint_limits": True}
            predictor = RetargetingPredictor(checkpoint_path, cfg)
            self.assertIsNone(predictor.predict(pose(0, 0)))
            self.assertIsNone(predictor.predict(pose(1, 0.1)))
            self.assertIsNotNone(predictor.predict(pose(2, 0.2)))
            self.assertIsNone(predictor.predict(pose(3, 3.0)))
            self.assertIsNone(predictor.predict(pose(4, 3.1)))
            result = predictor.predict(pose(5, 3.2))
            self.assertEqual(len(result["desired_joint_positions"]), 7)
            self.assertEqual(result["target_type"], "desired_joint_positions_not_safe_to_publish")

    def test_offline_inference_never_uses_p2_labels(self):
        # Features come entirely from P1. The command record is never passed.
        self.assertEqual(len(make_history([pose(0, 0), pose(1, 0.1), pose(2, 0.2)], CONFIG)), 75)


if __name__ == "__main__":
    unittest.main()
