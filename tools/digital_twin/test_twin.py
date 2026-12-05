"""Run: python3 -m unittest discover -s tools/digital_twin -v. No ROS needed."""
import math
import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core import ArmGate, JOINTS, positions
from gateway import Twin, local_url
from ros_agent import ElectricGripper, urdf_limits


def ready_gate(allow=True):
    gate = ArmGate({n: (-2, 2) for n in JOINTS}, allow)
    gate.feedback(dict.fromkeys(JOINTS, 0.0), 10)
    gate.enabled, gate.assembly_at = True, 10
    gate.cuff = {side: (False, 10) for side in ('left', 'right')}
    return gate


class GateTests(unittest.TestCase):
    def test_readiness_details_distinguish_assembly_and_cuff_feedback(self):
        gate = ready_gate()
        gate.enabled = False
        gate.assembly_inhibit = 'Baxter assembly reports an asserted emergency stop'
        gate.cuff['left'] = (False, 0)
        gate.cuff['right'] = (True, 10)
        self.assertEqual(gate.readiness_issues(10), [
            'Baxter assembly reports an asserted emergency stop',
            'Left lower-cuff feedback is missing or stale',
            'Right lower cuff is pressed or reports an unknown state',
        ])
        with self.assertRaisesRegex(ValueError, 'emergency stop'):
            gate.begin('controller', 10, arm='right')

    def test_passive_default_cannot_arm_or_publish(self):
        gate = ready_gate(False)
        with self.assertRaises(ValueError):
            gate.begin('s', 10)
        self.assertIsNone(gate.output(10))

    def test_rejects_nonfinite_unknown_boolean_out_of_limit_and_incomplete(self):
        gate = ready_gate()
        for value in (math.nan, math.inf, True, '0', 3):
            with self.subTest(value=value), self.assertRaises(ValueError):
                positions({'left_s0': value}, gate.limits)
        with self.assertRaises(ValueError):
            positions({'head_pan': 0}, gate.limits)
        with self.assertRaises(ValueError):
            gate.feedback({'left_s0': 0}, 10)

    def test_limits_rate_and_never_catches_up_after_delay(self):
        gate = ready_gate()
        gate.begin('s', 10)
        gate.command({'left_s0': 0.2}, 's', 10)
        self.assertAlmostEqual(gate.output(10)['left_s0'], 0.004)
        self.assertAlmostEqual(gate.output(10.15)['left_s0'], 0.008)
        self.assertAlmostEqual(gate.output(10.151)['left_s0'], 0.0082)

    def test_deadline_latches_and_old_session_cannot_replay(self):
        gate = ready_gate()
        gate.begin('s', 10)
        gate.command({'left_s0': 0.2}, 's', 10)
        self.assertIsNone(gate.output(10.26))
        self.assertIsNotNone(gate.fault)
        with self.assertRaises(ValueError):
            gate.command({'left_s0': 0.1}, 's', 10.26)

    def test_cuff_disable_stale_and_tracking_error_stop(self):
        for condition in ('cuff', 'disabled', 'feedback', 'assembly', 'tracking'):
            gate = ready_gate()
            gate.begin('s', 10)
            gate.command({'left_s0': 0.2}, 's', 10)
            if condition == 'cuff':
                gate.cuff['left'] = (True, 10)
            elif condition == 'disabled':
                gate.enabled = False
            elif condition == 'feedback':
                gate.feedback_at = 0
            elif condition == 'assembly':
                gate.assembly_at = 0
            else:
                gate.last_output = dict(gate.actual, left_s0=0.21)
            with self.subTest(condition=condition):
                self.assertIsNone(gate.output(10.01))
                self.assertIsNone(gate.session)

    def test_large_jump_and_session_mismatch_rejected(self):
        gate = ready_gate()
        gate.begin('s', 10)
        for values, session in (({'left_s0': 0.3}, 's'), ({'left_s0': 0.1}, 'old')):
            with self.assertRaises(ValueError):
                gate.command(values, session, 10)

    def test_scoped_lease_is_exclusive_and_only_outputs_the_selected_arm(self):
        gate = ready_gate()
        gate.begin('controller', 10, arm='right')
        with self.assertRaises(ValueError):
            gate.begin('other', 10)
        with self.assertRaises(ValueError):
            gate.command({'left_s0': 0.1}, 'controller', 10.01)
        gate.command({'right_s0': 0.1}, 'controller', 10.01)
        self.assertEqual(set(gate.output(10.02)), {n for n in JOINTS if n.startswith('right_')})
        self.assertIsNone(gate.output(10.27))

    def test_scoped_lease_times_out_even_before_the_first_target(self):
        gate = ready_gate()
        gate.begin('controller', 10, arm='right')
        with self.assertRaises(ValueError):
            gate.command({'right_s0': 0.1}, 'controller', 10.26)
        self.assertIsNone(gate.output(10.26))
        self.assertIsNone(gate.session)

    def test_urdf_requires_complete_real_limits(self):
        xml = '<robot>' + ''.join('<joint name="%s"><limit lower="-1" upper="1"/></joint>'
                                 % n for n in JOINTS) + '</robot>'
        self.assertEqual(set(urdf_limits(xml)), set(JOINTS))
        with self.assertRaises(ValueError):
            urdf_limits('<robot/>')


class GripperTests(unittest.TestCase):
    def test_feedback_requires_fresh_calibrated_electric_hardware(self):
        gripper = ElectricGripper(None, None)
        gripper.properties = SimpleNamespace(id=7, ui_type=2, ELECTRIC_GRIPPER=2,
                                             controls_position=True, senses_grip=True)
        gripper.state = SimpleNamespace(id=7, position=60., STATE_TRUE=1, STATE_FALSE=0,
                                        enabled=1, calibrated=1, ready=0, error=0, reverse=0,
                                        moving=1, gripping=0, command_sender='last-command')
        gripper.received = 10.
        self.assertTrue(gripper.feedback(10.1)['usable'])
        self.assertTrue(gripper.feedback(10.1)['moving'])
        self.assertEqual(gripper.feedback(10.1)['opening'], 0.6)
        self.assertIsNone(gripper.feedback(10.4))
        gripper.state.error = 2
        self.assertFalse(gripper.feedback(10.1)['usable'])
        self.assertEqual(gripper.issues(10.1), ['Gripper error=2'])
        gripper.properties.ui_type = 1
        self.assertIsNone(gripper.feedback(10.1))


class TwinTests(unittest.TestCase):
    def setUp(self):
        self.twin = Twin('http://127.0.0.1:8001', 'http://127.0.0.1:8766', 'x' * 32, True)
        self.twin.startup_pending = False
        self.state = dict(instance='robot1', sequence=1, feedback_age=0.01,
                          positions=dict.fromkeys(JOINTS, 0.1),
                          limits={n: [-2, 2] for n in JOINTS}, ready=True, session=None)
        self.calls = []

    def fake(self, base, path, secret, body=None):
        self.calls.append((base, path, body))
        if path == '/state':
            return self.state.copy()
        if path == '/arm':
            self.state['session'] = 'new_session'
            return {'session': 'new_session'}
        return {'accepted': True}

    @patch('gateway.time.monotonic', return_value=10)
    def test_initial_ready_connection_arms_once_without_issuing_motion(self, _clock):
        self.twin.startup_pending = True
        with patch('gateway.call', side_effect=self.fake):
            self.twin.tick()
            self.assertEqual(self.twin.mode, 'drive')
            self.assertFalse(any(c[1] == '/command' for c in self.calls))
            self.state.update(sequence=2, ready=False)
            self.twin.tick()
            self.assertEqual(self.twin.mode, 'follow')
            self.state.update(sequence=3, ready=True)
            self.twin.tick()
            self.assertEqual(self.twin.mode, 'follow')

    @patch('gateway.time.monotonic', return_value=10)
    def test_physical_feedback_reaches_simulator_without_echo_to_robot(self, _clock):
        with patch('gateway.call', side_effect=self.fake):
            self.twin.tick()
        self.assertEqual(self.calls, [
            (self.twin.agent, '/state', None),
            (self.twin.simulator, '/api/v1/robots/baxter/joints',
             {'positions': self.state['positions']})])
        self.assertEqual(self.twin.mode, 'follow')

    @patch('gateway.time.monotonic', return_value=10)
    def test_digital_command_only_after_drive_and_feedback_always_measured(self, _clock):
        with patch('gateway.call', side_effect=self.fake):
            self.twin.tick()
            with self.assertRaises(ValueError):
                self.twin.command({'left_s0': 0.2})
            self.twin.set_mode('drive')
            self.twin.command({'left_s0': 0.2})
        command = [c for c in self.calls if c[1] == '/command'][-1]
        self.assertEqual(command[2]['positions']['left_s0'], 0.2)
        self.assertEqual(self.twin.feedback['positions']['left_s0'], 0.1)

    @patch('gateway.time.monotonic', return_value=10)
    def test_disconnect_disarms_and_drops_pending_target(self, _clock):
        with patch('gateway.call', side_effect=self.fake):
            self.twin.tick()
            self.twin.set_mode('drive')
            self.twin.command({'left_s0': 0.2})
        with patch('gateway.call', side_effect=OSError('Disconnected')):
            self.twin.tick()
        self.assertEqual(self.twin.mode, 'follow')
        self.assertIsNone(self.twin.target)
        with self.assertRaises(ValueError):
            self.twin.command({'left_s0': 0.2})

    @patch('gateway.time.monotonic', return_value=10)
    def test_simulator_failure_does_not_dispatch_or_keep_drive(self, _clock):
        with patch('gateway.call', side_effect=self.fake):
            self.twin.tick()
            self.twin.set_mode('drive')
        def failed_sim(base, path, secret, body=None):
            if base == self.twin.simulator:
                raise OSError('Simulator disconnected')
            return self.fake(base, path, secret, body)
        self.state['sequence'] += 1
        with patch('gateway.call', side_effect=failed_sim):
            self.twin.tick()
        self.assertEqual(self.twin.mode, 'follow')

    @patch('gateway.time.monotonic', return_value=10)
    def test_repeated_feedback_is_not_fresh_and_restart_requires_restart(self, _clock):
        with patch('gateway.call', side_effect=self.fake):
            self.twin.tick()
            _clock.return_value = 10.21
            self.twin.tick()
            self.assertIsNotNone(self.twin.error)
            self.state.update(sequence=2, instance='robot2')
            self.twin.tick()
            self.assertIn('restarted', self.twin.error)

    def test_only_loopback_connections_supported(self):
        for url in ('http://example.com', 'https://127.0.0.1', 'http://127.0.0.1/path'):
            with self.assertRaises(argparse.ArgumentTypeError):
                local_url(url)


if __name__ == '__main__':
    unittest.main()
