"""Run from host_core: python -m unittest discover -s tests -p test_learning_training_v2.py -v"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from learning.evaluate_v2 import evaluate
from learning.model_v2 import HistoricalResidualMLP, position_limit_penalty
from learning.train_v2 import load_split, load_stats, train


class TrainingV2Tests(unittest.TestCase):
    def test_position_limit_penalty(self):
        q = torch.tensor([[0.0, 2.5], [-2.5, 0.4]], requires_grad=True)
        lower, upper = torch.tensor([-2., -2.]), torch.tensor([2., 2.])
        penalty = position_limit_penalty(q, lower, upper)
        self.assertGreater(float(penalty), 0)
        penalty.backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertGreater(float(q.grad[0, 1]), 0)
        self.assertLess(float(q.grad[1, 0]), 0)
        self.assertEqual(float(position_limit_penalty(torch.zeros(1, 2), lower, upper)), 0)

    def test_model_shape_and_backward(self):
        model = HistoricalResidualMLP(99, 7, [16, 8], 0.1, "relu")
        output = model(torch.zeros(4, 99))
        self.assertEqual(tuple(output.shape), (4, 7))
        output.mean().backward()
        self.assertTrue(any(param.grad is not None for param in model.parameters()))

    def test_train_evaluate_end_to_end_and_residual_label_invariants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            rng = np.random.default_rng(42)
            data = {}
            for name, count in (("train", 128), ("validation", 32), ("test", 32)):
                x = rng.normal(size=(count, 99)).astype(np.float32)
                x[:, -2:] = rng.uniform(0.01, 0.2, size=(count, 2))
                limb = np.array(["left" if i % 2 else "right" for i in range(count)])
                q_ref = rng.uniform(-0.25, 0.25, (count, 7)).astype(np.float32)
                signal = x[:, 0, None] * np.linspace(0.04, 0.10, 7, dtype=np.float32)
                y = np.asarray(signal + (limb == "left")[:, None] * 0.05, dtype=np.float32)
                abs_y = q_ref + y
                np.savez_compressed(root / f"{name}.npz", x=x, y=y, q_reference=q_ref,
                                    y_absolute=abs_y, limb=limb,
                                    time=np.arange(count, dtype=np.float64),
                                    experiment=np.repeat("synthetic", count))
                data[name] = (x, y)
            x, y = data["train"]
            np.savez_compressed(root / "normalisation.npz", x_mean=x.mean(0),
                                x_std=np.maximum(x.std(0), 1e-5), y_mean=y.mean(0),
                                y_std=np.maximum(y.std(0), 1e-5))
            features = {"use_hand_orientation": True, "include_elbow_angle": True,
                        "include_segment_lengths": True, "include_confidence": True,
                        "include_limb_one_hot": True, "include_history_age_seconds": True}
            metadata = {"schema_version": "2.0", "feature_dim": 99, "target_dim": 7,
                        "joint_spec": {"joint_suffixes": ["s0", "s1", "e0", "e1", "w0", "w1", "w2"],
                                       "joint_lower": [-2.0] * 7, "joint_upper": [2.0] * 7,
                                       "limbs": ["left", "right"]},
                        "split_method": "chronological_with_purge_one_or_two_experiments",
                        "history_steps": 3, "joint_history_steps": 3,
                        "features": features, "source_experiments": ["synthetic"],
                        "samples_per_split": {name: len(data[name][0]) for name in data}}
            (root / "metadata.json").write_text(json.dumps(metadata))
            conf = {"schema_version": "2.0", "features": copy.deepcopy(features),
                    "dataset": {"output_directory": str(root), "random_seed": 42,
                                "history_steps": 3, "joint_history_steps": 3},
                    "model": {"hidden_dimensions": [16, 16], "dropout": 0.0, "activation": "relu"},
                    "training": {"epochs": 5, "batch_size": 32, "learning_rate": 0.003,
                                 "weight_decay": 0.0, "early_stopping_patience": 3,
                                 "huber_beta": 1.0, "target_std_floor_rad": 0.05,
                                 "joint_limit_loss_weight": 1.0, "gradient_clip_norm": 2.0,
                                 "device": "cpu", "checkpoint_path": str(Path(tmp) / "checkpoint.pt"),
                                 "history_path": str(Path(tmp) / "history.json")},
                    "evaluation": {"output_directory": str(Path(tmp) / "evaluation")}}
            norm = load_stats(root, 0.05)
            ds = load_split(root, "train", norm)
            self.assertEqual(len(ds), 128)
            self.assertTrue(np.allclose(norm["y_scale"], np.maximum(norm["y_std"], 0.05)))
            result = train(conf)
            self.assertTrue(1 <= result["best_epoch"] <= 5)
            self.assertTrue(Path(conf["training"]["checkpoint_path"]).is_file())
            output = evaluate(conf)
            self.assertEqual(output["samples"], 32)
            self.assertTrue(np.isfinite(output["overall"]["v2_historical_residual_nn"]["rmse_rad"]))
            self.assertEqual(set(output["per_limb"]), {"left", "right"})
            with np.load(Path(tmp) / "evaluation" / "test_predictions.npz") as results:
                self.assertTrue(np.isfinite(results["prediction"]).all())
                self.assertEqual(results["prediction"].shape, (32, 7))


if __name__ == "__main__":
    unittest.main()
