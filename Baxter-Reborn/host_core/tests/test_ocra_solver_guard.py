"""Protect against accepting invalid SciPy results and ignored FD options."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.optimize import OptimizeResult

from controller.retargeting.ocra_optimizer import OCRAOptimizer
from controller.pose_receiver import PoseReceiver


class FakeModel:
    number_of_joints = 7
    lower_bounds = np.full(7, -2.0)
    upper_bounds = np.full(7, 2.0)
    joint_names = [f'left_{n}' for n in ('s0','s1','e0','e1','w0','w1','w2')]

    def clamp_joint_values(self, q):
        return np.clip(q, self.lower_bounds, self.upper_bounds)


class OptimizerGuardTests(unittest.TestCase):
    def setUp(self):
        self.optimizer = OCRAOptimizer.__new__(OCRAOptimizer)
        self.optimizer.robot_model = FakeModel()
        self.optimizer._maximum_output_joint_step = np.full(7, 5.0)
        self.optimizer.optimizer_config = SimpleNamespace(
            require_optimizer_success=False,
            maximum_runtime_seconds=5.0,
            require_cost_improvement=True,
            cost_improvement_tolerance=1e-8,
            maximum_iterations=100,
            maximum_function_evaluations=1200,
            function_tolerance=1e-9,
            gradient_tolerance=1e-6,
            finite_difference_step=1e-6,
            options={'maxls': 30},
        )
        self.optimizer.acceptance_config = SimpleNamespace(
            maximum_cost=2.0,
            maximum_skeleton_error=1.0,
            apply_step_check_to_first_frame=False,
        )

    def test_missing_or_nan_candidate_is_not_accepted(self):
        for raw in (None, np.full(7, np.nan), np.zeros(6), np.full(7, 5.0)):
            with self.subTest(raw=repr(raw)):
                candidate, valid = self.optimizer._extract_candidate(
                    OptimizeResult(x=raw), np.zeros(7)
                )
                self.assertFalse(valid)
                accepted, reasons = self.optimizer._accept_solution(
                    scipy_result=OptimizeResult(success=True),
                    elapsed_seconds=0.01,
                    initial_breakdown=SimpleNamespace(total_cost=1.0),
                    candidate_breakdown=SimpleNamespace(total_cost=0.5, skeleton_error=0.1),
                    candidate_q=candidate,
                    previous_q=np.zeros(7),
                    candidate_valid=valid,
                )
                self.assertFalse(accepted)
                self.assertTrue(any('invalid' in reason for reason in reasons))

    def test_finite_difference_step_is_effective_for_jac_none(self):
        options = self.optimizer._build_optimizer_options()
        self.assertEqual(options['eps'], 1e-6)
        self.assertNotIn('finite_diff_rel_step', options)

    def test_wall_time_deadline_rejects_without_advancing_p2(self):
        from dataclasses import replace
        from pathlib import Path
        from controller.controller_config import load_controller_config
        from controller.run_controller import build_limb_controllers

        cfg = load_controller_config(Path(__file__).resolve().parents[1] / 'config' / 'controller.yaml')
        _, optimizers = build_limb_controllers(cfg)
        optimizer = optimizers['left']
        optimizer.optimizer_config = replace(optimizer.optimizer_config, maximum_runtime_seconds=1e-9)
        q = np.asarray(cfg.limb_profile('left').initial_joint_values)
        fk = optimizer.robot_model.forward_kinematics(q)
        result = optimizer.solve_skeleton(fk.reduced_skeleton[:3], fk.end_effector_rotation)
        self.assertFalse(result.accepted)
        self.assertTrue(result.used_fallback)
        self.assertIn('deadline', result.message)
        self.assertIsNone(optimizer.previous_solution)

    def test_pose_receiver_rejects_old_epoch_timestamps(self):
        import time
        receiver = PoseReceiver.__new__(PoseReceiver)
        receiver.runtime_config = SimpleNamespace(
            maximum_pose_age_seconds=1.0,
            maximum_future_timestamp_seconds=1.0,
        )
        with self.assertRaisesRegex(ValueError, 'old'):
            receiver._validate_timestamp({'timestamp': time.time() - 5})
        receiver._validate_timestamp({'timestamp': time.time() - 0.1})


if __name__ == '__main__':
    unittest.main()
