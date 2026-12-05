"""Regression tests for independent P2 target and measured-state P3 execution."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from controller.controller_pipeline import ControllerPipeline
from controller.trajectory_generator import MeasuredStateTrajectoryGenerator

JOINT_NAMES = [f'left_{name}' for name in ('s0', 's1', 'e0', 'e1', 'w0', 'w1', 'w2')]


class Model:
    number_of_joints = 7
    def joint_dict_to_vector(self, positions):
        return np.array([positions[n] for n in JOINT_NAMES], dtype=float)
    def joint_vector_to_dict(self, joint_values):
        return dict(zip(JOINT_NAMES, map(float, joint_values)))
    def clamp_joint_values(self, joint_values):
        return np.clip(joint_values, -3, 3)


class Optimizer:
    limb = 'left'
    def __init__(self, model, target=1.0):
        self.robot_model = model
        self._previous_solution = np.zeros(7)
        self.target = target
    def set_previous_solution(self, q):
        self._previous_solution = np.asarray(q, dtype=float).copy()
    def solve(self, *args, **kwargs):
        self._previous_solution[:] = self.target
        return SimpleNamespace(
            accepted=True, used_fallback=False, message='accepted',
            joint_positions=self.robot_model.joint_vector_to_dict(np.full(7, self.target)),
            raw_metadata={'rejection_reasons': []}, success=True,
        )


class TestCommandReference(unittest.TestCase):
    def setUp(self):
        model = Model()
        optimizer = Optimizer(model)
        p = ControllerPipeline.__new__(ControllerPipeline)
        p.optimizers = {'left': optimizer}
        p.controlled_limbs = ('left',)
        p.last_joint_command = {'left': None}
        p._active_target_sources = {'left': None}
        p._hold_position_by_limb = {'left': None}
        p.trajectory_generator = MeasuredStateTrajectoryGenerator([0.05] * 7, True, True)
        p.config = SimpleNamespace(joint_names=lambda limb: JOINT_NAMES)
        p.runtime_config = SimpleNamespace(publish_fallback_commands=True, publish_repeated_hold_commands=True, maximum_pose_age_seconds=1.0)
        p.robot_state_config = SimpleNamespace(require_robot_state=True)
        p.calibration_config = SimpleNamespace(require_before_publish=False)
        p.diagnostics = SimpleNamespace(warn_if_needed=lambda result: None)
        p.human_arm_preprocessors = {'left': SimpleNamespace(process=lambda arm: SimpleNamespace(confidence=1.0, shoulder=np.zeros(3), elbow=np.ones(3), wrist=np.ones(3)*2))}
        p.experiment_recorder = None
        p.joint_publisher = SimpleNamespace(publish=Mock(return_value=True))
        p.last_result = {'left': None}
        p.last_processed_arm = {'left': None}
        p.last_processed_sequence_id = {'left': None}
        p.last_valid_pose_monotonic_time = {'left': None}
        p.last_valid_pose_source_timestamp = {'left': None}
        p.published_commands = 0
        p.hold_commands = 0
        p.hold_commands_by_limb = {'left': 0}
        p.published_commands_by_limb = {'left': 0}
        p.rejected_packets = 0
        p.rejected_packets_by_limb = {'left': 0}
        p.fallback_commands = 0
        p.fallback_commands_by_limb = {'left': 0}
        p.rate_limited_commands = 0
        p.measured_step_clamps = 0
        p.measured_step_clamps_by_limb = {'left': 0}
        p.measured_step_rejections = 0
        p.robot_state_rejections = 0
        p.calibration_blocked_commands = 0
        p._validate_controlled_arm = lambda **kwargs: None
        p._extract_hand_rotation = lambda **kwargs: None
        p._record_event = lambda **kwargs: None
        p.pose_is_stale = lambda limb: False
        p._prepare_robot_state_for_cycle = lambda limb: SimpleNamespace(joint_positions=np.zeros(7))
        p._latest_robot_state = lambda limb, require_fresh: SimpleNamespace(joint_positions=np.full(7, self.measured))
        self.measured = 0.0
        self.p = p
        self.optimizer = optimizer

    def process(self):
        import controller.controller_pipeline as m
        prior = m.extract_arm_from_landmarks
        try:
            m.extract_arm_from_landmarks = lambda **kwargs: object()
            return self.p._process_limb('left', {'landmarks': {}, 'arms': {'left': {'valid': True}}}, 1, 1234.0)
        finally:
            m.extract_arm_from_landmarks = prior

    def test_p2_is_not_overwritten_by_limited_p3(self):
        self.assertTrue(self.process())
        self.assertAlmostEqual(self.p.last_joint_command['left']['left_s0'], 0.05)
        np.testing.assert_allclose(self.optimizer._previous_solution, 1.0)
        self.assertAlmostEqual(self.p.trajectory_generator.target('left')['left_s0'], 1.0)
        self.assertEqual(self.p.measured_step_clamps, 1)

    def test_trajectory_progresses_without_new_p1_or_optimisation(self):
        self.assertTrue(self.process())
        self.measured = 0.05
        self.assertTrue(self.p.advance_targets())
        self.assertAlmostEqual(self.p.last_joint_command['left']['left_s0'], 0.10)
        np.testing.assert_allclose(self.optimizer._previous_solution, 1.0)

    def test_rate_limited_first_step_is_published_later(self):
        self.p.joint_publisher.publish = Mock(side_effect=[False, True])
        self.assertFalse(self.process())
        self.assertIsNone(self.p.last_joint_command['left'])
        self.assertTrue(self.p.trajectory_generator.has_target('left'))
        self.assertTrue(self.p.advance_targets())
        self.assertAlmostEqual(self.p.last_joint_command['left']['left_s0'], 0.05)
        np.testing.assert_allclose(self.optimizer._previous_solution, 1.0)

    def test_stale_pose_stops_target_execution(self):
        self.assertTrue(self.process())
        self.p.pose_is_stale = lambda limb: True
        self.assertFalse(self.p.advance_targets())
        self.assertFalse(self.p.trajectory_generator.has_target('left'))

    def test_stale_hold_latches_measured_position_not_old_p3(self):
        self.assertTrue(self.process())
        self.measured = 0.025
        self.p.pose_is_stale = lambda limb: True
        self.assertTrue(self.p.hold_last_command(stale_only=True))
        self.assertAlmostEqual(self.p.last_joint_command['left']['left_s0'], 0.025)
        self.assertTrue(self.p.joint_publisher.publish.call_args.kwargs['hold'])
        self.assertFalse(self.p.trajectory_generator.has_target('left'))
        self.measured = 0.03
        self.assertTrue(self.p.hold_last_command(stale_only=True))
        self.assertAlmostEqual(self.p.last_joint_command['left']['left_s0'], 0.025)

    def test_only_first_published_step_creates_training_label(self):
        self.p.experiment_recorder = SimpleNamespace(
            record_controller_input=Mock(return_value=42),
            record_command=Mock(),
        )
        self.assertTrue(self.process())
        self.measured = 0.05
        self.assertTrue(self.p.advance_targets())
        calls = self.p.experiment_recorder.record_command.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].kwargs['controller_input_sequence_id'], 42)
        self.assertEqual(calls[1].kwargs['controller_input_sequence_id'], 42)
        self.assertFalse(calls[1].kwargs['controller_metadata']['accepted'])
        self.assertEqual(calls[1].kwargs['controller_metadata']['command_type'], 'trajectory_follow')


if __name__ == '__main__':
    unittest.main()
