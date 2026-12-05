"""Offline-only V8 tests; no Gazebo, camera or UDP command publication."""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers, build_controller
from controller.retargeting.experimental_optimizer import (
    ExperimentalIKOptimizer, load_experimental_settings,
)
from learning.experimental_ik import search
from learning.experimental_ik_dataset import generate
from learning.experimental_ik_nn import NeuralIK, model_fingerprint


class ExperimentalIKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_controller_config('config/controller.yaml')
        cls.settings = load_experimental_settings('config/experimental_ik.yaml')
        _, cls.ocra = build_limb_controllers(cls.config)
        cls.model = cls.ocra['left'].robot_model
        cls.cost = cls.ocra['left'].cost_function
        cls.q0 = np.asarray(cls.config.limb_profile('left').initial_joint_values)
        cls.q_goal = cls.model.clamp_joint_values(cls.q0 + np.array([.2,.1,.2,-.1,.2,.1,.2]))
        cls.fk_goal = cls.model.forward_kinematics(cls.q_goal)

    def test_generator_feasible_and_model_metadata(self):
        data = generate(self.model, samples=30, seed=7)
        self.assertEqual(data['x'].shape, (30, 22))
        self.assertEqual(data['q_goal'].shape, (30, 7))
        self.assertEqual(str(data['fingerprint']), model_fingerprint(self.model))
        self.assertTrue(np.all(data['q_goal'] >= self.model.lower_bounds - 1e-6))
        self.assertTrue(np.all(data['q_goal'] <= self.model.upper_bounds + 1e-6))

    def test_cma_improves_and_respects_budget(self):
        result = search('cma_es', self.cost, self.fk_goal.reduced_skeleton[:3],
                        self.q0, self.fk_goal.end_effector_rotation,
                        max_evaluations=60, max_seconds=2, population=10, seed=12)
        self.assertLessEqual(result.cost, result.initial_cost + 1e-10)
        self.assertLessEqual(result.evaluations, 60)
        self.assertGreaterEqual(result.evaluations, 1)
        self.assertTrue(np.all(result.joint_values >= self.model.lower_bounds))
        self.assertTrue(np.all(result.joint_values <= self.model.upper_bounds))

    def test_de_improves_and_respects_budget(self):
        result = search('de', self.cost, self.fk_goal.reduced_skeleton[:3],
                        self.q0, self.fk_goal.end_effector_rotation,
                        max_evaluations=60, max_seconds=2, population=10, seed=12)
        self.assertLessEqual(result.cost, result.initial_cost + 1e-10)
        self.assertLessEqual(result.evaluations, 60)
        self.assertTrue(np.all(result.joint_values >= self.model.lower_bounds))
        self.assertTrue(np.all(result.joint_values <= self.model.upper_bounds))

    def test_experimental_optimizer_preserves_result_contract(self):
        optimizer = ExperimentalIKOptimizer(
            self.config, self.model, self.cost,
            replace(self.settings, max_evaluations=40, population=8))
        optimizer.reset(self.q0)
        optimizer.set_measured_joint_state(self.q0)
        result = optimizer.solve_skeleton(self.fk_goal.reduced_skeleton[:3],
                                          self.fk_goal.end_effector_rotation,
                                          source_timestamp=123, source_sequence_id=7)
        self.assertEqual(result.optimizer_name, 'cma_es')
        self.assertEqual(set(result.joint_positions), set(self.model.joint_names))
        self.assertEqual(result.source_sequence_id, 7)
        self.assertEqual(result.raw_metadata['backend'], 'cma_es')
        self.assertTrue(np.isfinite(result.final_cost))

    def test_opt_in_guard_blocks_non_dry_run(self):
        self.assertFalse(self.config.runtime.dry_run)
        with self.assertRaisesRegex(RuntimeError, 'allow-experimental-motion'):
            build_controller('config/controller.yaml',
                             experimental_config='config/experimental_ik.yaml')

    def test_neural_training_and_fingerprint_guard(self):
        from learning.experimental_ik_train import train
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / 'train.npz'
            ckpt = root / 'model.pt'
            np.savez_compressed(dataset, **generate(self.model, samples=48, seed=22))
            report = train(dataset, ckpt, epochs=2, batch_size=16)
            self.assertTrue(np.isfinite(report['test_joint_rmse_rad']))
            nn = NeuralIK(self.model, ckpt)
            candidate = nn.predict(self.fk_goal.reduced_skeleton[:3],
                                   self.fk_goal.end_effector_rotation, self.q0)
            self.assertEqual(candidate.shape, (7,))
            self.assertTrue(np.all(candidate >= self.model.lower_bounds))
            _, right = build_limb_controllers(self.config)
            with self.assertRaisesRegex(ValueError, 'differs'):
                NeuralIK(right['right'].robot_model, ckpt)

    def test_missing_orientation_is_rejected_by_neural(self):
        from learning.experimental_ik_nn import encode_features
        with self.assertRaisesRegex(ValueError, 'rotation'):
            encode_features(self.model, self.fk_goal.reduced_skeleton[:3], None, self.q0)


if __name__ == '__main__':
    unittest.main()
