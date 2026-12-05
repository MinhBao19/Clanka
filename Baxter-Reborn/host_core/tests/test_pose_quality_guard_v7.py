"""V7 regressions: impossible depth, source changes, fallback and per-arm safety."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from pose_module.coordinate_transform import CoordinateTransformer
from communication.pose_publisher import PosePublisher

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'perception.yaml'


def body():
    p = np.zeros((33, 3), dtype=np.float32)
    p[11] = [0.20, 0.40, 1.20]
    p[12] = [-0.20, 0.40, 1.20]
    p[13] = [0.38, 0.60, 1.20]
    p[14] = [-0.38, 0.60, 1.20]
    p[15] = [0.52, 0.80, 1.20]
    p[16] = [-0.52, 0.80, 1.20]
    p[23] = [0.18, 0.85, 1.20]
    p[24] = [-0.18, 0.85, 1.20]
    return p


def skeleton(t=0.0, world=None, camera=None, camera_valid=True, quality=None, measured_valid=None):
    world = body() if world is None else world
    valid = np.zeros(33, dtype=bool)
    valid[[11, 12, 13, 14, 15, 16, 23, 24]] = True
    packet = {
        'timestamp': t, 'world_positions': world,
        'valid': valid.copy(),
        'confidence': np.where(valid, 0.99, 0.0).astype(np.float32),
    }
    if camera is not None:
        packet['camera_positions'] = camera
        packet['camera_position_valid'] = valid.copy() if camera_valid else np.zeros(33, dtype=bool)
        if quality is not None:
            packet['depth_quality'] = np.full(33, quality, dtype=np.float32)
    if measured_valid is not None:
        packet['measured_valid'] = measured_valid
    return packet


class QualityGuardTests(unittest.TestCase):
    def setUp(self):
        self.t = CoordinateTransformer(CONFIG)

    def test_impossible_realsense_forearm_invalidates_only_left_wrist(self):
        camera = body()
        camera[15] = camera[13] + np.array([0.0, 0.0, 1.90])
        self.t.active_source = 'realsense_camera'
        result = self.t.transform(skeleton(1.0, camera=camera))
        self.assertEqual(result['source_coordinate_frame'], 'realsense_camera')
        self.assertFalse(result['valid'][15])
        self.assertTrue(all(result['valid'][i] for i in [12, 14, 16]))
        self.assertIn('forearm_length_out_of_range', result['pose_rejection_reasons']['left'])

    def test_impossible_depth_cannot_activate_realsense(self):
        camera = body()
        camera[15] = camera[13] + [0.0, 0.0, 1.90]
        camera[16] = camera[14] + [0.0, 0.0, 1.90]
        for i in range(12):
            result = self.t.transform(skeleton(i * .1, camera=camera))
        self.assertEqual(result['source_coordinate_frame'], 'mediapipe_world')
        self.assertIn('forearm_length_out_of_range', result['realsense_candidate_rejections']['left'])
        self.assertIn('forearm_length_out_of_range', result['realsense_candidate_rejections']['right'])

    def test_large_wrist_jump_with_plausible_forearm_rejected_then_recovers(self):
        self.t.active_source = 'realsense_camera'
        first = self.t.transform(skeleton(1.0, camera=body()))
        self.assertTrue(first['valid'][15])
        spike = body()
        spike[15] = [0.20, 0.60, 1.65]  # 0.48 m forearm, but huge 0.5 m wrist jump
        second = self.t.transform(skeleton(1.1, camera=spike))
        self.assertFalse(second['valid'][15])
        self.assertTrue(second['valid'][16])
        self.assertIn('wrist_relative_jump', second['pose_rejection_reasons']['left'])
        third = self.t.transform(skeleton(1.2, camera=body()))
        self.assertTrue(third['valid'][15])

    def test_mediapipe_world_forearm_outlier_also_rejected(self):
        world = body()
        world[15] = world[13] + [0, 0, 0.97]
        result = self.t.transform(skeleton(1.0, world=world))
        self.assertFalse(result['valid'][15])
        self.assertTrue(result['valid'][16])
        self.assertIn('forearm_length_out_of_range', result['pose_rejection_reasons']['left'])

    def test_low_quality_depth_is_not_selected(self):
        for i in range(8):
            result = self.t.transform(skeleton(i*.1, camera=body(), quality=0.01))
        self.assertEqual(result['source_coordinate_frame'], 'mediapipe_world')

    def test_held_mediapipe_landmark_cannot_become_fresh_depth(self):
        measured = skeleton()['valid'].copy()
        measured[15] = False
        self.t.active_source = 'realsense_camera'
        result = self.t.transform(skeleton(1.0, camera=body(), measured_valid=measured))
        self.assertFalse(result['valid'][15])
        self.assertTrue(result['valid'][16])

    def test_no_blending_across_source_switch_and_exact_quarantine(self):
        camera = body() * np.array([1.4, 1.0, 1.0], dtype=np.float32)
        results = []
        for i in range(18):
            out = self.t.transform(skeleton(i*.1, camera=camera))
            results.append(out)
        changed = [i for i, out in enumerate(results) if out['source_coordinate_frame'] == 'realsense_camera'][0]
        self.assertEqual(changed, self.t.realsense_enable_frames-1)
        self.assertTrue(all(results[i]['source_transition_active'] for i in range(changed, changed+8)))
        self.assertFalse(results[changed+8]['source_transition_active'])
        expected, _, _ = self.t._full_body_transform(camera, skeleton()['valid'])
        np.testing.assert_allclose(results[changed]['body_positions'], expected)
        self.assertTrue(np.all(results[changed]['body_velocities'] == 0))
        self.assertTrue(results[changed]['pose_guard_blocked'])

    def test_degenerate_shoulders_fallback_instead_of_exception(self):
        world = body()
        world[12] = world[11]
        result = self.t.transform(skeleton(1.0, world=world))
        self.assertEqual(result['body_frame_mode'], 'fallback')
        self.assertTrue(result['pose_guard_blocked'])

    def test_publisher_blocks_fallback_and_transition_but_keeps_diagnostics(self):
        publisher = PosePublisher.__new__(PosePublisher)
        publisher.sequence_id = 1
        for mode, transition in [('fallback', False), ('upper_body', True)]:
            sk = {
                'body_positions': body(), 'body_velocities': np.zeros((33,3)),
                'valid': skeleton()['valid'], 'confidence': np.ones(33),
                'coordinate_system': {'units':'metres','x_axis':'forward','y_axis':'anatomical_left','z_axis':'up'},
                'body_frame_mode': mode, 'source_transition_active': transition,
                'hands': {'left': {'valid': True, 'orientation': {'valid': True}}},
            }
            pkt = publisher._build_packet(sk, 123.0)
            self.assertFalse(pkt['arms']['left']['valid'])
            self.assertFalse(pkt['arms']['right']['valid'])
            self.assertFalse(pkt['hands']['left']['valid'])
            self.assertFalse(pkt['hands']['left']['orientation']['valid'])
            self.assertTrue(pkt['landmarks']['left_wrist']['valid'])  # diagnostic remains available
            self.assertTrue(pkt['perception_metadata']['pose_guard_blocked'])

    def test_async_guard_clears_target_and_blocks_older_worker(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from controller.controller_pipeline import ControllerPipeline
        from controller.dual_arm_executor import LimbSolve
        pipeline = ControllerPipeline.__new__(ControllerPipeline)
        pipeline.controlled_limbs = ('left', 'right')
        pipeline.last_processed_sequence_id = {'left': 5, 'right': 6}
        pipeline._hold_due_to_rejection = {'left': False, 'right': False}
        pipeline._active_target_sources = {'left': {'source_timestamp': 1}, 'right': {'source_timestamp': 1}}
        pipeline._hold_position_by_limb = {'left': {'left_s0': 0.1}, 'right': {'right_s0': 0.1}}
        pipeline.trajectory_generator = SimpleNamespace(clear_target=Mock())
        pipeline._hold_last_command_for_limb = Mock(return_value=True)
        pipeline.block_unsafe_pose({
            'sequence_id': 9,
            'perception_metadata': {'pose_guard_blocked': True},
        })
        self.assertEqual(pipeline.last_processed_sequence_id, {'left': 9, 'right': 9})
        self.assertEqual(pipeline.trajectory_generator.clear_target.call_count, 2)
        self.assertEqual(pipeline._hold_last_command_for_limb.call_count, 2)
        self.assertTrue(all(pipeline._hold_due_to_rejection.values()))
        self.assertIsNone(pipeline._active_target_sources['left'])
        self.assertIsNone(pipeline._active_target_sources['right'])
        pipeline._hold_due_to_stall = {'left': False, 'right': False}
        pipeline.runtime_config = SimpleNamespace(maximum_pose_age_seconds=1.0,
            maximum_future_timestamp_seconds=1.0)
        older = LimbSolve('left', {'timestamp': 123.0, 'sequence_id': 8}, 123.0, 8)
        self.assertFalse(pipeline.commit_limb_candidate(older))

    def test_publisher_includes_raw_six_point_source_snapshot(self):
        publisher = PosePublisher.__new__(PosePublisher)
        publisher.sequence_id = 1
        packet = publisher._build_packet({
            'body_positions': body(), 'body_velocities': np.zeros((33,3)),
            'world_positions': body(), 'camera_positions': body() * 1.05,
            'depth_quality': np.full(33, 0.75), 'landmark_depth_metres': np.full(33, 1.2),
            'camera_position_valid': skeleton()['valid'],
            'valid': skeleton()['valid'], 'confidence': np.ones(33),
            'coordinate_system': {'units':'metres','x_axis':'forward','y_axis':'anatomical_left','z_axis':'up'},
            'body_frame_mode': 'upper_body',
        }, 123.0)
        raw = packet['perception_metadata']['raw_arm_landmarks']
        self.assertEqual(len(raw['realsense_camera']), 6)
        self.assertEqual(len(raw['mediapipe_world_filtered']), 6)
        self.assertEqual(len(raw['realsense_camera']['left_wrist']), 3)
        self.assertAlmostEqual(packet['perception_metadata']['raw_depth_quality']['left_wrist'], 0.75)
        self.assertAlmostEqual(packet['perception_metadata']['raw_depth_metres']['left_wrist'], 1.2)

    def test_publisher_rejects_only_bad_arm_not_both(self):
        publisher = PosePublisher.__new__(PosePublisher)
        publisher.sequence_id = 1
        valid = skeleton()['valid'].copy()
        valid[15] = False
        pkt = publisher._build_packet({
            'body_positions': body(), 'body_velocities': np.zeros((33,3)),
            'valid': valid, 'confidence': np.ones(33),
            'coordinate_system': {'units':'metres','x_axis':'forward','y_axis':'anatomical_left','z_axis':'up'},
            'body_frame_mode': 'upper_body', 'source_transition_active': False,
        }, 123.0)
        self.assertFalse(pkt['arms']['left']['valid'])
        self.assertTrue(pkt['arms']['right']['valid'])
        self.assertFalse(pkt['perception_metadata']['pose_guard_blocked'])


if __name__ == '__main__':
    unittest.main()
