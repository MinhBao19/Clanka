"""V9.1 regression tests: causal labels, TF audit, warm start, held-out split.

No ROS nodes, UDP publication, Gazebo motion or OCRA modifications.
"""
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np

from controller.controller_config import load_controller_config
from controller.run_controller import build_limb_controllers
from controller.policy.settings import load_policy_settings
from controller.policy.evolutionary_policy import EvolutionaryPolicy, cem_action
from learning.pose_to_action.dataset import collect
from learning.pose_to_action.audit import audit_fk, audit_labels
from learning.pose_to_action.recorded_cases import load_recorded_cases, split_recorded_cases
from learning.pose_to_action.generate_teacher_data import generate
from learning.pose_to_action.merge_teacher_data import merge
from learning.pose_to_action.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]


class V91Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_controller_config(ROOT / 'config/controller.yaml')
        _, opts = build_limb_controllers(cls.cfg)
        cls.model = opts['left'].robot_model
        cls.cost = opts['left'].cost_function
        cls.settings = load_policy_settings(ROOT / 'config/policy_controller.yaml')

    def _make_recording(self, directory, count=50, clipped=False):
        m = self.model
        q = m.joint_centres
        goal = np.clip(q + 0.3, m.lower_bounds, m.upper_bounds)
        fk = m.forward_kinematics(goal)
        pose = {'shoulder': [0, 0, 0], 'elbow': fk.reduced_skeleton[1].tolist(),
                'wrist': fk.reduced_skeleton[2].tolist(),
                'hand_orientation': fk.end_effector_rotation.tolist()}
        measured_fk = m.forward_kinematics(q)
        packets = []
        inputs = []
        commands = []
        for i in range(count):
            t = float(i + 1)
            packets.append({'timestamp': t - 0.1, 'packet': {
                'limb': 'left', 'joint_names': list(m.joint_names),
                'joint_positions': q.tolist(), 'session_id': 'test', 'frame_id': 'torso',
                'semantic_points': (measured_fk.reduced_skeleton + np.array([1, 2, 3])).tolist(),
                'end_effector_rotation': measured_fk.end_effector_rotation.tolist()}})
            inputs.append({'sequence_id': i, 'timestamp': t, 'limb': 'left',
                           'source_sequence_id': i, 'source_timestamp': t + 100,
                           'target': pose, 'valid': True, 'confidence': 0.99})
            delta = 0.08 if clipped else 0.02
            commands.append({'timestamp': t + 0.02, 'limb': 'left', 'hold': False,
                             'valid': True, 'controller_input_sequence_id': i,
                             'source_sequence_id': i, 'source_timestamp': t + 100,
                             'sent_joint_positions': dict(zip(m.joint_names, (q + delta).tolist()))})
        for name, rows in (('robot_state.jsonl', packets),
                           ('controller_input.jsonl', inputs), ('commands.jsonl', commands)):
            (directory / name).write_text('\n'.join(json.dumps(row) for row in rows) + '\n')

    def test_fk_audit_compares_relative_tf_not_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self._make_recording(path)
            report = audit_fk(path, self.model, stride=1)
            self.assertEqual(report['counts']['fk_comparisons'], 50)
            self.assertLess(report['position_error_m']['wrist']['mean'], 1e-9)
            self.assertLess(report['end_effector_orientation_error_degrees']['mean'], 1e-4)

    def test_clipped_recorded_commands_can_be_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self._make_recording(path, count=4, clipped=True)
            x, y, _, counts = collect(path, self.model, drop_clipped_actions=False)
            self.assertEqual(len(x), 4)
            self.assertEqual(counts['action_clipped'], 4)
            self.assertLessEqual(np.max(np.abs(y)), 0.060001)
            with self.assertRaisesRegex(ValueError, 'No valid'):
                collect(path, self.model, drop_clipped_actions=True)

    def test_model_cost_audit_is_counterfactual(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self._make_recording(path, count=5)
            report = audit_labels(path, self.model, self.cost)
            self.assertEqual(report['samples_evaluated'], 5)
            self.assertIsNotNone(report['fraction_model_cost_improved'])

    def test_recorded_case_split_is_purged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self._make_recording(path)
            cases, counts = load_recorded_cases(path, self.model, stride=1)
            self.assertEqual(counts['accepted'], 50)
            train = split_recorded_cases(cases, 'train')
            val = split_recorded_cases(cases, 'val')
            test = split_recorded_cases(cases, 'test')
            self.assertGreater(len(train), 0)
            self.assertGreater(len(val), 0)
            self.assertGreater(len(test), 0)
            self.assertGreater(val[0]['timestamp'] - train[-1]['timestamp'], 2)
            self.assertGreater(test[0]['timestamp'] - val[-1]['timestamp'], 2)

    def test_cem_warm_start_and_first_step_gate(self):
        m = self.model
        q = m.joint_centres
        goal = np.clip(q + 0.3, m.lower_bounds, m.upper_bounds)
        fk = m.forward_kinematics(goal)
        action, meta = cem_action(self.cost, fk.reduced_skeleton[:3], fk.end_effector_rotation,
                                  q, lower=m.lower_bounds, upper=m.upper_bounds,
                                  maximum_action_rad=0.06, horizon=2, population=8,
                                  iterations=2, max_seconds=0.03,
                                  initial_sequence=np.zeros((2, 7)))
        self.assertTrue(meta['warm_start_used'])
        self.assertLessEqual(np.max(np.abs(action)), 0.060001)
        self.assertGreater(meta['objective_calls'], 0)
        if np.linalg.norm(action) > 1e-7:
            before = self.cost.objective(q, fk.reduced_skeleton[:3], q, fk.end_effector_rotation)
            after = self.cost.objective(q + action, fk.reduced_skeleton[:3], q, fk.end_effector_rotation)
            self.assertLess(after, before)

    def test_evolutionary_policy_warm_start_resets(self):
        m = self.model
        q = m.joint_centres
        goal = np.clip(q + 0.2, m.lower_bounds, m.upper_bounds)
        fk = m.forward_kinematics(goal)
        policy = EvolutionaryPolicy(self.cost, m, replace(self.settings, evolutionary_horizon=2,
                                                         evolutionary_population=8,
                                                         evolutionary_iterations=2,
                                                         evolutionary_warm_start=True))
        _, first = policy.act(None, fk.reduced_skeleton[:3], fk.end_effector_rotation, q)
        _, second = policy.act(None, fk.reduced_skeleton[:3], fk.end_effector_rotation, q)
        self.assertFalse(first['warm_start_used'])
        self.assertTrue(second['warm_start_used'])
        policy.reset()
        _, third = policy.act(None, fk.reduced_skeleton[:3], fk.end_effector_rotation, q)
        self.assertFalse(third['warm_start_used'])

    def test_teacher_generation_and_recorded_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            experiment = path / 'recording'
            experiment.mkdir()
            self._make_recording(experiment)
            data = path / 'teacher.npz'
            report = generate(ROOT / 'config/controller.yaml', ROOT / 'config/policy_controller.yaml',
                              [str(experiment)], 'left', data, stride=2, max_cases=5,
                              rollout_steps=2, perturbation_rad=0.15, augmentations_per_case=2)
            self.assertGreater(report['samples'], 0)
            with np.load(data, allow_pickle=False) as z:
                self.assertEqual(str(z['recorded_split'].item()), 'train')
                self.assertEqual(len(z['x']), report['samples'])
            result = evaluate(ROOT / 'config/controller.yaml', ROOT / 'config/policy_controller.yaml',
                              'left', methods=('hold',), episodes=2, steps=2,
                              case_mode='recorded', experiments=[str(experiment)])
            self.assertEqual(result['target_source'], 'recorded_human_P1')
            self.assertTrue(result['runtime_action_gate'])

    def test_merge_rejects_different_experiment_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            inputs = []
            for i in range(2):
                p = path / f'{i}.npz'
                np.savez_compressed(p, x=np.zeros((5, 30), dtype=np.float32),
                                    y=np.zeros((5, 7), dtype=np.float32),
                                    timestamp=np.arange(5), group=np.zeros(5, dtype=int),
                                    limb=np.array('left'), fingerprint=np.array('fingerprint'),
                                    maximum_action_rad=np.array(0.06),
                                    recorded_split=np.array('train'),
                                    experiment_ids=np.array(['a' if i == 0 else 'b']),
                                    teacher=np.array('cem_kinematic_mpc_v91'))
                inputs.append(str(p))
            with self.assertRaisesRegex(ValueError, 'provenance'):
                merge(inputs, path / 'merged.npz')
            with np.load(inputs[0]) as z:
                pass
            merge([inputs[0], inputs[0]], path / 'merged.npz')
            with np.load(path / 'merged.npz') as z:
                self.assertEqual(len(z['x']), 10)


if __name__ == '__main__':
    unittest.main()
