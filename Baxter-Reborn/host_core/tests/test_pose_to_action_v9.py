"""V9 offline tests. No ROS, Gazebo, UDP or physical robot required."""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers, build_controller
from controller.policy.features import FEATURE_SIZE, observation, estimated_velocity
from controller.policy.settings import load_policy_settings
from controller.policy.policy_adapter import PoseToActionAdapter
from controller.policy.evolutionary_policy import cem_action
from learning.pose_to_action.dataset import collect
from learning.pose_to_action.train_bc import split_indices
from learning.pose_to_action.rollout import KinematicEpisode

ROOT = Path(__file__).resolve().parents[1]


class PoseToActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_controller_config(ROOT / 'config/controller.yaml')
        _, opt = build_limb_controllers(cls.config)
        cls.model = opt['left'].robot_model
        cls.cost = opt['left'].cost_function
        cls.settings = load_policy_settings(ROOT / 'config/policy_controller.yaml')
        cls.q = np.asarray(cls.config.limb_profile('left').initial_joint_values, dtype=float)
        cls.fk = cls.model.forward_kinematics(cls.q)

    def test_observation_schema_and_missing_orientation(self):
        x = observation(self.fk.reduced_skeleton[:3], self.fk.end_effector_rotation,
                        self.q, np.zeros(7), self.model.lower_bounds, self.model.upper_bounds)
        self.assertEqual(x.shape, (FEATURE_SIZE,))
        self.assertEqual(x[15], 1.0)
        y = observation(self.fk.reduced_skeleton[:3], None, self.q,
                        np.zeros(7), self.model.lower_bounds, self.model.upper_bounds)
        self.assertEqual(y[15], 0.0)
        self.assertTrue(np.all(y[6:15] == 0))

    def test_observation_rejects_nan(self):
        q = self.q.copy()
        q[0] = np.nan
        with self.assertRaises(ValueError):
            observation(self.fk.reduced_skeleton[:3], None, q, np.zeros(7),
                        self.model.lower_bounds, self.model.upper_bounds)

    def test_velocity_causal_and_gap_safe(self):
        self.assertTrue(np.allclose(estimated_velocity(np.zeros(7), 1.0, np.ones(7) * 0.1, 1.1), 1))
        self.assertTrue(np.allclose(estimated_velocity(np.zeros(7), 1.0, np.ones(7), 1.001), 0))
        self.assertTrue(np.allclose(estimated_velocity(np.zeros(7), 1.0, np.ones(7), 2.0), 0))

    def test_evolutionary_action_is_bounded(self):
        goal = np.clip(self.q + 0.15, self.model.lower_bounds, self.model.upper_bounds)
        fk = self.model.forward_kinematics(goal)
        action, meta = cem_action(self.cost, fk.reduced_skeleton[:3], fk.end_effector_rotation,
                                  self.q, lower=self.model.lower_bounds, upper=self.model.upper_bounds,
                                  maximum_action_rad=0.06, population=10, iterations=3,
                                  horizon=2, max_seconds=0.15, seed=1)
        self.assertEqual(action.shape, (7,))
        self.assertLessEqual(float(np.max(np.abs(action))), 0.060001)
        self.assertGreater(meta['evaluations'], 0)

    def test_adapter_is_independent_and_proposes_increment(self):
        adapter = PoseToActionAdapter(self.config, self.model, self.cost, replace(self.settings, backend="evolutionary"))
        # Evolutionary backend does not load a neural checkpoint.
        adapter.set_measured_joint_state(self.q)
        goal = np.clip(self.q + 0.2, self.model.lower_bounds, self.model.upper_bounds)
        fk = self.model.forward_kinematics(goal)
        arm = SimpleNamespace(limb='left', points=fk.reduced_skeleton[:3],
                              timestamp=100.0, sequence_id=5)
        result = adapter.solve(arm, fk.end_effector_rotation)
        self.assertTrue(np.isfinite(result.joint_values).all())
        self.assertLessEqual(float(np.max(np.abs(result.joint_values - self.q))), 0.060001)
        self.assertEqual(result.optimizer_name, 'pose_to_action_evolutionary')
        self.assertNotEqual(result.optimizer_name, 'OCRAOptimizer')
        self.assertFalse(result.used_fallback)

    def test_adapter_requires_fresh_measured_state(self):
        adapter = PoseToActionAdapter(self.config, self.model, self.cost, replace(self.settings, backend="evolutionary"))
        arm = SimpleNamespace(limb='left', points=self.fk.reduced_skeleton[:3],
                              timestamp=100.0, sequence_id=5)
        with self.assertRaisesRegex(RuntimeError, 'P4'):
            adapter.solve(arm, self.fk.end_effector_rotation)

    def test_neural_checkpoint_schema_and_adapter(self):
        import torch
        from controller.policy.neural_policy import network
        from learning.experimental_ik_nn import model_fingerprint
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'left.pt'
            net = network((16, 16))
            for param in net.parameters():
                torch.nn.init.zeros_(param)
            torch.save({'schema': 'pose_to_action_bc_v1', 'limb': 'left',
                        'fingerprint': model_fingerprint(self.model),
                        'maximum_action_rad': self.settings.maximum_action_rad,
                        'hidden': [16, 16], 'state_dict': net.state_dict(),
                        'x_mean': np.zeros(FEATURE_SIZE).tolist(),
                        'x_std': np.ones(FEATURE_SIZE).tolist()}, checkpoint)
            settings = replace(self.settings, backend='neural', checkpoints={'left': str(checkpoint)})
            adapter = PoseToActionAdapter(self.config, self.model, self.cost, settings)
            adapter.set_measured_joint_state(self.q)
            arm = SimpleNamespace(limb='left', points=self.fk.reduced_skeleton[:3],
                                  timestamp=100.0, sequence_id=5)
            result = adapter.solve(arm, self.fk.end_effector_rotation)
            self.assertTrue(np.allclose(result.joint_values, self.q))
            self.assertFalse(result.accepted)  # no-op cannot claim task improvement
            self.assertFalse(result.used_fallback)
            with self.assertRaises(ValueError):
                PoseToActionAdapter(self.config, self.model, self.cost,
                                    replace(settings, maximum_action_rad=0.03))

    def test_independent_policy_factory_cannot_publish_without_opt_in(self):
        # This test must not depend on the user's controller.yaml dry_run value.
        # Force the unsafe case in memory, without editing their configuration.
        unsafe_config = replace(
            self.config,
            runtime=replace(self.config.runtime, dry_run=False),
        )
        with patch('controller.run_controller.load_controller_config',
                   return_value=unsafe_config):
            with self.assertRaisesRegex(RuntimeError, 'opt-in'):
                build_controller(str(ROOT / 'config/controller.yaml'),
                                 optimizer_factory=lambda *_: None)

    def test_causal_dataset_uses_p4_before_command(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            q = self.q.copy()
            joints = list(self.model.joint_names)
            target = {'shoulder': [0, 0, 0], 'elbow': self.fk.reduced_skeleton[1].tolist(),
                      'wrist': self.fk.reduced_skeleton[2].tolist(),
                      'hand_orientation': self.fk.end_effector_rotation.tolist()}
            p1 = {'sequence_id': 2, 'timestamp': 1.0, 'source_timestamp': 100.0,
                  'source_sequence_id': 42, 'limb': 'left', 'target': target,
                  'confidence': 0.99, 'valid': True}
            cmd = {'timestamp': 1.2, 'limb': 'left', 'hold': False, 'valid': True,
                   'controller_input_sequence_id': 2, 'source_sequence_id': 42,
                   'source_timestamp': 100.0,
                   'sent_joint_positions': dict(zip(joints, (q + 0.03).tolist()))}
            def state(t, qvalues):
                return {'timestamp': t, 'packet': {'limb': 'left', 'joint_names': joints,
                       'joint_positions': qvalues.tolist(), 'session_id': 'a'}}
            rows = {'controller_input.jsonl': [p1], 'commands.jsonl': [cmd],
                    'robot_state.jsonl': [state(1.10, q - 0.01), state(1.15, q),
                                          state(1.30, q + 0.5)]}
            for name, values in rows.items():
                (path / name).write_text('\n'.join(json.dumps(r) for r in values) + '\n')
            x, y, t, counts = collect(path, self.model, maximum_action_rad=0.06)
            self.assertEqual(x.shape, (1, FEATURE_SIZE))
            self.assertTrue(np.allclose(y[0], 0.03))
            self.assertEqual(counts['accepted'], 1)

    def test_split_is_chronological_and_purged(self):
        t = np.arange(100, dtype=float)
        g = np.zeros(100, dtype=int)
        tr, va, te = split_indices(t, g, purge_seconds=2.0)
        self.assertLess(t[tr].max() + 2, t[va].min())
        self.assertLess(t[va].max() + 2, t[te].min())

    def test_surrogate_is_explicit_and_joint_bounded(self):
        env = KinematicEpisode(self.model, self.cost, self.fk.reduced_skeleton[:3],
                               self.fk.end_effector_rotation, self.q)
        with self.assertRaises(ValueError):
            env.step(np.ones(7) * 0.5)
        env.step(np.zeros(7))
        self.assertEqual(env.metrics()['steps'], 1)


if __name__ == '__main__':
    unittest.main()
