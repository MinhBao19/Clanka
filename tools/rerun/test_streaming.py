import time
import unittest
from unittest.mock import patch
from uuid import UUID

import numpy as np

from streaming import BatchPublisher, HEADER, LatestSlot, Sample, decode_frame


REVISION = UUID(int=1).hex


def state(value=1.234567890123456e-12, sim_time=1.0):
    return dict(time=sim_time, joints={
        'left_s0': dict(position=value, velocity=-value),
        'right_s0': dict(position=2 * value, velocity=-2 * value),
    }, actuators={'motor': dict(force=value, control=0.0)})


def frame(step, sim_time=None):
    transforms = np.array([[step / 1000, 0, 0, 0, 0, 0, 1]], dtype='<f4')
    return dict(revision=REVISION, step=step,
                sim_time=step / 30 if sim_time is None else sim_time,
                transforms=transforms)


class StreamingTests(unittest.TestCase):
    @patch('streaming.rr.set_time')
    @patch('streaming.rr.log')
    def test_default_live_rows_group_series_without_rounding(self, log, set_time):
        publisher = BatchPublisher([], {'baxter': state()}, REVISION, log_api='rows')
        log.reset_mock()
        publisher.add_telemetry(Sample({'baxter': state()}, 1_000_000_000, time.monotonic()))
        publisher.flush()
        self.assertEqual(log.call_count, 4)
        path, scalars = log.call_args_list[0].args
        self.assertEqual(path, 'telemetry/baxter/joints/position')
        self.assertEqual(scalars.scalars.as_arrow_array().to_pylist(),
                         [state()['joints']['left_s0']['position'],
                          state()['joints']['right_s0']['position']])
        self.assertEqual(set_time.call_args_list[0].args[0], 'log_time')

    def test_slow_viewer_gets_latest_pose_not_a_fifo_backlog(self):
        slot = LatestSlot()
        for step in range(100_000):
            slot.put(Sample(step, step, 0))
        self.assertEqual(slot.take().value, 99_999)
        self.assertEqual(slot.overwritten, 99_999)
        self.assertIsNone(slot.take())

    @patch('streaming.rr.send_columns')
    @patch('streaming.rr.log')
    def test_multiple_timesteps_and_series_keep_full_precision(self, log, send):
        publisher = BatchPublisher([], {'baxter': state()}, REVISION)
        now = time.monotonic()
        for i in range(2):
            publisher.add_telemetry(Sample(
                {'baxter': state(sim_time=i / 10)}, 1_000_000_000 + i, now))
        publisher.flush()
        self.assertEqual(send.call_count, 4)  # four metrics, not one call per joint
        call = send.call_args_list[0]
        rows = list(call.kwargs['columns'])[0].as_arrow_array().to_pylist()
        self.assertEqual(rows, [[state()['joints']['left_s0']['position'],
                                 state()['joints']['right_s0']['position']]] * 2)
        indexes = call.kwargs['indexes']
        self.assertEqual([index.timeline_name() for index in indexes], ['log_time', 'sim_time'])
        self.assertEqual(indexes[1].as_arrow_array().cast('int64').to_pylist(), [0, 100_000_000])

    @patch('streaming.rr.send_columns')
    @patch('streaming.rr.log')
    def test_binary_transform_columns_match_simulator_poses(self, log, send):
        publisher = BatchPublisher([0], {}, REVISION)
        now = time.monotonic()
        for step in (1, 2):
            publisher.add_render(Sample(frame(step), step, now))
        publisher.flush()
        self.assertEqual(send.call_count, 1)
        columns = list(send.call_args.kwargs['columns'])
        arrays = [column.as_arrow_array().to_pylist() for column in columns]
        # Transform3D encodes one vector/quaternion instance per time row.
        self.assertEqual(arrays[0][0], [frame(1)['transforms'][0, :3].tolist()])
        self.assertEqual(arrays[1][1], [[0.0, 0.0, 0.0, 1.0]])

    @patch('streaming.rr.send_columns')
    @patch('streaming.rr.log')
    def test_old_samples_are_dropped_instead_of_replaying_arm_motion(self, log, send):
        publisher = BatchPublisher([0], {}, REVISION, max_age=0.1)
        publisher.add_render(Sample(frame(1), 1, time.monotonic() - 1))
        publisher.flush()
        send.assert_not_called()
        self.assertEqual(publisher.expired, 1)

    @patch('streaming.rr.send_columns')
    @patch('streaming.rr.log')
    def test_paused_simulation_does_not_relog_identical_transforms(self, log, send):
        publisher = BatchPublisher([0], {}, REVISION)
        for _ in range(100):
            publisher.add_render(Sample(frame(1), 1, time.monotonic()))
            publisher.flush()
        self.assertEqual(send.call_count, 1)

    @patch('streaming.rr.send_columns')
    @patch('streaming.rr.log')
    def test_reset_keeps_wall_time_live_and_accepts_new_poses(self, log, send):
        publisher = BatchPublisher([0], {}, REVISION)
        for step, sim_time in ((20, 1000.0), (0, 0.0)):
            publisher.add_render(Sample(frame(step, sim_time), step, time.monotonic()))
        publisher.flush()
        self.assertEqual(send.call_count, 2)

    def test_binary_decoder_rejects_truncated_payload(self):
        header = HEADER.pack(b'RSIM', 1, 1, UUID(int=1).bytes, 1, 0.1, 1)
        with self.assertRaisesRegex(ValueError, 'length'):
            decode_frame(header)
        payload = header + frame(1)['transforms'].tobytes()
        decoded = decode_frame(payload)
        np.testing.assert_array_equal(decoded['transforms'], frame(1)['transforms'])


if __name__ == '__main__':
    unittest.main()
