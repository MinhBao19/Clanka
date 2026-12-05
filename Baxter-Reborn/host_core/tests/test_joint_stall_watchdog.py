"""Regressions for laptop-camera experiment 2026-11-05_153026.

These tests prove safety handling of a stalled actuator, not that the
underlying Gazebo or hardware obstruction has been repaired.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from controller.joint_stall_watchdog import JointStallEvent, JointStallWatchdog
from controller.controller_pipeline import ControllerPipeline
from controller.trajectory_generator import MeasuredStateTrajectoryGenerator
from controller.controller_config import load_controller_config
from pathlib import Path


JOINTS = [f'left_{suffix}' for suffix in ('s0', 's1', 'e0', 'e1', 'w0', 'w1', 'w2')]


def monitor():
    return JointStallWatchdog(
        enabled=True, duration_seconds=2.0,
        minimum_target_error_rad=0.30,
        minimum_command_error_rad=0.07,
        maximum_progress_rad=0.015,
        maximum_observation_gap_seconds=0.5,
    )


def observe(m, *, limb='left', q2=0.8, q3=0.1, q4=0.0, t=0.0):
    name = f'{limb}_s1'
    return m.observe(
        limb=limb, desired={name: q2}, command={name: q3},
        measured={name: q4}, now=t,
    )


class StallWatchdogTests(unittest.TestCase):
    def test_immobile_joint_latches_after_two_seconds(self):
        m = monitor()
        self.assertIsNone(observe(m, t=0.0))
        for t in [0.25, 0.5, 1.0, 1.5]:
            self.assertIsNone(observe(m, t=t))
        event = observe(m, t=2.0)
        self.assertEqual(event.joint_name, 'left_s1')
        self.assertGreaterEqual(event.duration_seconds, 2.0)
        self.assertIs(m.latched_event('left'), event)

    def test_real_progress_resets_window(self):
        m = monitor()
        self.assertIsNone(observe(m, t=0.0))
        for i in range(1, 20):
            t = 0.25 * i
            q4 = i * 0.02
            self.assertIsNone(observe(m, t=t, q4=q4, q3=q4+0.1))
        self.assertIsNone(m.latched_event('left'))

    def test_small_target_error_never_triggers(self):
        m = monitor()
        for t in [0, 0.25, 0.5, 1.0, 2.0, 3.0]:
            self.assertIsNone(observe(m, t=t, q2=0.1))
        self.assertIsNone(m.latched_event('left'))

    def test_sign_reversal_and_observation_gap_restart_window(self):
        m = monitor()
        observe(m, t=0)
        observe(m, t=1.0)
        observe(m, t=1.25, q2=-0.8, q3=-0.1)
        self.assertIsNone(observe(m, t=2.0, q2=-0.8, q3=-0.1))
        self.assertIsNone(observe(m, t=3.0, q2=-0.8, q3=-0.1))  # gap resets
        self.assertIsNone(m.latched_event('left'))

    def test_one_arm_stall_does_not_stop_other(self):
        m = monitor()
        observe(m, limb='left', t=0)
        for t in [0.4, 0.8, 1.2, 1.6, 2.0]:
            observe(m, limb='left', t=t)
            observe(m, limb='right', t=t, q4=t*0.1, q3=t*0.1+0.1)
        self.assertIsNotNone(m.latched_event('left'))
        self.assertIsNone(m.latched_event('right'))
        m.reset('left')
        self.assertIsNone(m.latched_event('left'))

    def test_disabled_watchdog_is_nonintrusive(self):
        m = monitor()
        m.enabled = False
        for t in [0, 0.5, 1.0, 1.5, 2.0, 2.5]:
            self.assertIsNone(observe(m, t=t))

    def test_both_configs_enable_watchdog(self):
        config_dir = Path(__file__).resolve().parents[1] / 'config'
        for name in ('controller.yaml', 'controller_gazebo_tracking_v1.yaml'):
            cfg = load_controller_config(config_dir / name)
            self.assertTrue(cfg.robot_state_control.stall_watchdog.enabled)
            self.assertAlmostEqual(cfg.robot_state_control.stall_watchdog.duration_seconds, 2.0)


class Model:
    def joint_dict_to_vector(self, positions):
        return np.asarray([positions[n] for n in JOINTS], dtype=float)

    def joint_vector_to_dict(self, values):
        return dict(zip(JOINTS, map(float, values)))

    def clamp_joint_values(self, values):
        return np.clip(values, -3, 3)


class PipelineIntegrationTests(unittest.TestCase):
    def test_stall_latches_hold_and_blocks_future_p2(self):
        p = ControllerPipeline.__new__(ControllerPipeline)
        model = Model()
        p.controlled_limbs = ('left',)
        p.optimizers = {'left': SimpleNamespace(robot_model=model)}
        p.trajectory_generator = MeasuredStateTrajectoryGenerator([0.1] * 7, True, True)
        p.trajectory_generator.set_target('left', dict(zip(JOINTS, [0.8] * 7)), model)
        p._active_target_sources = {'left': {
            'source_timestamp': 1234.0, 'source_sequence_id': 1,
            'confidence': 1.0, 'controller_input_sequence_id': None,
            'label_pending': True, 'optimizer_success': True,
        }}
        p._hold_due_to_stall = {'left': False}
        p._hold_position_by_limb = {'left': None}
        p._record_event = Mock()
        p._hold_last_command_for_limb = Mock(return_value=True)
        p._latest_robot_state = Mock(return_value=SimpleNamespace(joint_positions=np.zeros(7)))
        p._enforce_measured_state_step = lambda limb, joint_positions, measured_state: model.joint_vector_to_dict(np.full(7, 0.1))
        p.pose_is_stale = lambda limb: False
        p.calibration_config = SimpleNamespace(require_before_publish=False)
        p.robot_state_config = SimpleNamespace(require_robot_state=True)
        p.runtime_config = SimpleNamespace(maximum_pose_age_seconds=1.0)
        p.joint_publisher = SimpleNamespace(publish=Mock(return_value=True))
        p.last_processed_arm = {'left': None}
        p.last_result = {'left': None}
        p.stall_watchdog = SimpleNamespace(observe=Mock(return_value=JointStallEvent(
            'left', 'left_s1', 2.0, 0.0, 0.8, 0.1, 0.0,
        )))
        self.assertFalse(p._publish_active_target_step('left'))
        self.assertTrue(p._hold_due_to_stall['left'])
        self.assertFalse(p.trajectory_generator.has_target('left'))
        p._hold_last_command_for_limb.assert_called_once_with('left')
        p.joint_publisher.publish.assert_not_called()
        self.assertEqual(p._record_event.call_args.kwargs['event'], 'joint_stall')
        self.assertFalse(p.commit_limb_candidate(SimpleNamespace(limb='left')))


if __name__ == '__main__':
    unittest.main()
