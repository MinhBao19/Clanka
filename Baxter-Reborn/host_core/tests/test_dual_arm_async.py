"""Async OCRA worker / executor separation regressions."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from controller.dual_arm_executor import LatestOnlySolver, LimbSolve
from controller.controller_pipeline import ControllerPipeline


class AsyncWorkersTests(unittest.TestCase):
    def test_pose_receiver_nowait_never_waits_for_first_packet(self):
        from controller.pose_receiver import PoseReceiver
        receiver = PoseReceiver.__new__(PoseReceiver)
        receiver.socket = Mock()
        receiver.config = SimpleNamespace(socket_timeout_seconds=0.05)
        receiver.receive = Mock(side_effect=BlockingIOError())
        self.assertIsNone(receiver.receive_latest_nowait())
        receiver.socket.setblocking.assert_called_once_with(False)
        receiver.socket.settimeout.assert_called_once_with(0.05)

    def test_two_slow_arms_do_not_block_submit_or_each_other(self):
        def solve(limb, packet):
            time.sleep(0.10)
            return LimbSolve(limb, packet, packet['timestamp'], packet['sequence_id'])

        solver = LatestOnlySolver(('left', 'right'), solve)
        solver.start()
        try:
            start = time.monotonic()
            solver.submit({'timestamp': 123.0, 'sequence_id': 1})
            self.assertLess(time.monotonic() - start, 0.03)
            results = {}
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and len(results) < 2:
                results.update(solver.take_completed())
                time.sleep(0.002)
            self.assertEqual(set(results), {'left', 'right'})
            self.assertLess(time.monotonic() - start, 0.20)
        finally:
            self.assertEqual(solver.stop(), [])

    def test_busy_worker_discards_old_pending_pose(self):
        started = __import__('threading').Event()
        gate = __import__('threading').Event()
        def solve(limb, packet):
            if packet['sequence_id'] == 1:
                started.set()
                gate.wait(timeout=1.0)
            return LimbSolve(limb, packet, packet['timestamp'], packet['sequence_id'])
        solver = LatestOnlySolver(('left',), solve)
        solver.start()
        try:
            solver.submit({'timestamp': 123.0, 'sequence_id': 1})
            self.assertTrue(started.wait(0.5))
            solver.submit({'timestamp': 124.0, 'sequence_id': 2})
            solver.submit({'timestamp': 125.0, 'sequence_id': 3})
            gate.set()
            deadline = time.monotonic() + 1.0
            while solver.completed['left'] < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(solver.completed['left'], 2)
            self.assertEqual(solver.overwritten['left'], 1)
            self.assertEqual(solver.take_completed()['left'].sequence_id, 3)
        finally:
            gate.set()
            self.assertEqual(solver.stop(), [])

    def test_stale_solver_result_cannot_replace_target(self):
        pipeline = ControllerPipeline.__new__(ControllerPipeline)
        pipeline.controlled_limbs = ('left',)
        pipeline.last_processed_sequence_id = {'left': 9}
        pipeline.runtime_config = SimpleNamespace(
            maximum_pose_age_seconds=0.5, maximum_future_timestamp_seconds=1.0
        )
        pipeline._record_event = Mock()
        old = LimbSolve('left', {'timestamp': time.time() - 2, 'sequence_id': 10},
                        time.time() - 2, 10)
        self.assertFalse(pipeline.commit_limb_candidate(old))
        pipeline._record_event.assert_called_once()
        self.assertEqual(pipeline.last_processed_sequence_id['left'], 9)

    def test_commit_installs_p2_without_sending_p3(self):
        pipeline = ControllerPipeline.__new__(ControllerPipeline)
        pipeline.controlled_limbs = ('left',)
        pipeline.last_processed_sequence_id = {'left': None}
        pipeline.last_processed_arm = {'left': None}
        pipeline.last_result = {'left': None}
        pipeline.last_valid_pose_monotonic_time = {'left': None}
        pipeline.last_valid_pose_source_timestamp = {'left': None}
        pipeline._active_target_sources = {'left': None}
        pipeline._hold_position_by_limb = {'left': None}
        pipeline._hold_due_to_rejection = {'left': False}
        pipeline.runtime_config = SimpleNamespace(
            maximum_pose_age_seconds=1.0, maximum_future_timestamp_seconds=1.0,
            perception_dropout_grace_seconds=0.2,
        )
        pipeline.calibration_config = SimpleNamespace(require_before_publish=False)
        pipeline.experiment_recorder = None
        pipeline.diagnostics = SimpleNamespace(warn_if_needed=Mock())
        pipeline._record_event = Mock()
        pipeline.trajectory_generator = SimpleNamespace(set_target=Mock(), clear_target=Mock())
        pipeline.optimizers = {'left': SimpleNamespace(robot_model=object())}
        pipeline.joint_publisher = SimpleNamespace(publish=Mock())
        pipeline.received_packets = 0
        pipeline.processed_packets = 0
        arm = SimpleNamespace(confidence=0.9)
        result = SimpleNamespace(accepted=True, success=True, joint_positions={'left_s0': 0.5})
        now = time.time()
        candidate = LimbSolve('left', {'timestamp': now, 'sequence_id': 12}, now, 12,
                              processed_arm=arm, optimization_result=result)
        self.assertTrue(pipeline.commit_limb_candidate(candidate))
        pipeline.trajectory_generator.set_target.assert_called_once()
        pipeline.joint_publisher.publish.assert_not_called()
        self.assertEqual(pipeline._active_target_sources['left']['source_sequence_id'], 12)
        self.assertFalse(pipeline._hold_due_to_rejection['left'])

    def test_main_thread_owns_p3_publication(self):
        # A worker result may be ready, but cannot call the publisher.
        pipeline = ControllerPipeline.__new__(ControllerPipeline)
        pipeline._validate_controlled_arm = Mock()
        pipeline._prepare_robot_state_for_cycle = Mock(return_value=None)
        pipeline.human_arm_preprocessors = {'left': SimpleNamespace(process=Mock(return_value=object()))}
        pipeline._extract_hand_rotation = Mock(return_value=None)
        pipeline.optimizers = {'left': SimpleNamespace(solve=Mock(return_value=object()))}
        pipeline.joint_publisher = SimpleNamespace(publish=Mock())
        import controller.controller_pipeline as mod
        original = mod.extract_arm_from_landmarks
        mod.extract_arm_from_landmarks = lambda **kw: object()
        try:
            candidate = pipeline.solve_limb_candidate('left', {'timestamp': 1234, 'sequence_id': 2, 'landmarks': {}})
            self.assertIsNone(candidate.error)
            self.assertIsNotNone(candidate.optimization_result)
            pipeline.joint_publisher.publish.assert_not_called()
        finally:
            mod.extract_arm_from_landmarks = original


class CommandClockTests(unittest.TestCase):
    def test_slow_workers_do_not_delay_command_ticks(self):
        from controller.run_controller import _run_async_loop
        import threading
        from unittest.mock import Mock
        now = time.monotonic()
        class FakeReceiver:
            def __init__(self):
                self.count = 0
            def receive_latest_nowait(self, on_packet=None):
                self.count += 1
                if time.monotonic() - now > 0.48:
                    raise KeyboardInterrupt()
                if self.count % 3 == 0:
                    packet = {'timestamp': time.time(), 'sequence_id': self.count}
                    on_packet(packet)
                    return packet
                return None
            def statistics(self):
                return {}
        ticks = []
        pipeline = SimpleNamespace(
            config=SimpleNamespace(
                runtime=SimpleNamespace(update_rate_hz=15.0),
                scheduling=SimpleNamespace(robot_state_update_interval_seconds=0.02, idle_sleep_seconds=0.001),
                controlled_limbs=('left', 'right'),
                optimizer=SimpleNamespace(maximum_runtime_seconds=0.5),
            ),
            enable_async_ocra=Mock(),
            solve_limb_candidate=lambda limb, packet: (time.sleep(0.15) or LimbSolve(
                limb, packet, packet['timestamp'], packet['sequence_id'])),
            advance_targets=lambda: ticks.append(time.monotonic()),
            pose_is_stale=lambda: False,
            hold_last_command=Mock(),
            update_robot_state_and_calibration=Mock(),
            commit_limb_candidate=Mock(),
            runtime_state='READY',
        )
        try:
            _run_async_loop(
                FakeReceiver(), None,
                SimpleNamespace(statistics=lambda: {}),
                SimpleNamespace(print_runtime_state=lambda **kw: None),
                pipeline, SimpleNamespace(record_perception=lambda packet: None),
            )
        except KeyboardInterrupt:
            pass
        self.assertGreaterEqual(len(ticks), 6)
        intervals = [b-a for a, b in zip(ticks, ticks[1:])]
        self.assertLess(max(intervals), 0.12)


if __name__ == '__main__':
    unittest.main()
