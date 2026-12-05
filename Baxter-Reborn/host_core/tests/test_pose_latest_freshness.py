"""Tests for the dual-arm stale-UDP-queue mitigation."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from controller.pose_receiver import PoseReceiver


class PoseLatestFreshnessTests(unittest.TestCase):
    def test_drains_queue_and_records_each_accepted_packet(self):
        receiver = PoseReceiver.__new__(PoseReceiver)
        receiver.socket = Mock()
        receiver.config = SimpleNamespace(socket_timeout_seconds=0.05)
        receiver.receive = Mock(side_effect=[
            {"sequence_id": 1},
            {"sequence_id": 2},
            None,  # invalid packet: should not replace the latest valid one
            {"sequence_id": 4},
            BlockingIOError(),
        ])
        seen = []
        newest = receiver.receive_latest(on_packet=seen.append)
        self.assertEqual(newest["sequence_id"], 4)
        self.assertEqual([p["sequence_id"] for p in seen], [1, 2, 4])
        receiver.socket.setblocking.assert_called_once_with(False)
        receiver.socket.settimeout.assert_called_once_with(0.05)

    def test_restores_socket_timeout_on_callback_failure(self):
        receiver = PoseReceiver.__new__(PoseReceiver)
        receiver.socket = Mock()
        receiver.config = SimpleNamespace(socket_timeout_seconds=0.05)
        receiver.receive = Mock(side_effect=[
            {"sequence_id": 1},
            {"sequence_id": 2},
        ])
        def fail_on_second(packet):
            if packet["sequence_id"] == 2:
                raise RuntimeError("recording failed")
        with self.assertRaisesRegex(RuntimeError, "recording failed"):
            receiver.receive_latest(on_packet=fail_on_second)
        receiver.socket.settimeout.assert_called_once_with(0.05)

    def test_stale_epoch_timestamp_rejected(self):
        receiver = PoseReceiver.__new__(PoseReceiver)
        receiver.runtime_config = SimpleNamespace(
            maximum_pose_age_seconds=1.0,
            maximum_future_timestamp_seconds=1.0,
        )
        with self.assertRaisesRegex(ValueError, "old"):
            receiver._validate_timestamp({"timestamp": time.time() - 2.0})
        receiver._validate_timestamp({"timestamp": time.time() - 0.1})


if __name__ == "__main__":
    unittest.main()
