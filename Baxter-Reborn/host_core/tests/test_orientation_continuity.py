"""Hand association and temporal SO(3) continuity regression tests."""
import math
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from pose_module.hand_orientation_stabilizer import HandOrientationStabilizer
from pose_module.hand_processor import HandProcessor
from pose_module.skeleton_filter import SkeletonFilter
from communication.pose_publisher import PosePublisher


FILTER_CONFIG = {
    'smoothing_alpha': 0.4,
    'maximum_angular_speed_deg_s': 420,
    'jump_threshold_degrees': 115,
    'jump_wrist_motion_metres': 0.06,
    'jump_confirmation_frames': 3,
    'confirmation_tolerance_degrees': 35,
    'dropout_hold_seconds': 0.15,
    'reset_after_seconds': 0.5,
}


def orientation(angle):
    return {'valid': True, 'rotation_matrix': Rotation.from_euler('z', angle, degrees=True).as_matrix()}


class OrientationTests(unittest.TestCase):
    def test_one_frame_180_flip_is_suppressed(self):
        f = HandOrientationStabilizer(FILTER_CONFIG)
        p = np.zeros(3)
        f.update('left', orientation(0), 0, p)
        out = f.update('left', orientation(179), 0.067, p)
        self.assertEqual(out['filter_status'], 'jump_suppressed')
        self.assertLess(Rotation.from_matrix(out['rotation_matrix']).magnitude(), 0.01)
        out = f.update('left', orientation(0), 0.134, p)
        self.assertLess(Rotation.from_matrix(out['rotation_matrix']).magnitude(), 0.01)

    def test_sustained_large_rotation_is_rate_limited(self):
        f = HandOrientationStabilizer(FILTER_CONFIG)
        p = np.zeros(3)
        f.update('left', orientation(0), 0, p)
        f.update('left', orientation(179), 0.067, p)
        f.update('left', orientation(179), 0.134, p)
        out = f.update('left', orientation(179), 0.201, p)
        self.assertEqual(out['filter_status'], 'smoothed')
        angle = math.degrees(Rotation.from_matrix(out['rotation_matrix']).magnitude())
        self.assertGreater(angle, 1)
        self.assertLessEqual(angle, 420 * 0.067 + 0.01)

    def test_short_dropout_then_expiry(self):
        f = HandOrientationStabilizer(FILTER_CONFIG)
        f.update('right', orientation(20), 0.0, np.zeros(3))
        self.assertEqual(f.update('right', None, 0.10)['filter_status'], 'brief_dropout_hold')
        self.assertIsNone(f.update('right', None, 0.20))

    def test_hand_association_uses_image_wrist_not_label(self):
        p = HandProcessor('config/perception.yaml')
        img = np.zeros((33, 3), dtype=float)
        img[15, :2] = [0.2, 0.4]
        img[16, :2] = [0.8, 0.4]
        valid = np.zeros(33, dtype=bool)
        valid[[15, 16]] = True
        hands = SimpleNamespace(
            hand_landmarks=[
                [SimpleNamespace(x=0.79, y=0.4)],
                [SimpleNamespace(x=0.21, y=0.4)],
            ],
            handedness=[
                [SimpleNamespace(category_name='Left')],
                [SimpleNamespace(category_name='Right')],
            ],
        )
        self.assertEqual(p._associate_hands(hands, {'image_positions': img, 'valid': valid}),
                         {0: 'right', 1: 'left'})

    def test_held_landmark_retains_decaying_controller_confidence(self):
        f = SkeletonFilter('config/perception.yaml')
        def skel(t, conf):
            return {'timestamp': t, 'image_positions': np.zeros((33, 3), dtype=np.float32),
                    'world_positions': np.zeros((33, 3), dtype=np.float32),
                    'confidence': np.full(33, conf, dtype=np.float32)}
        f.process(skel(0.0, 0.9))
        held = f.process(skel(0.1, 0.1))
        self.assertTrue(held['held_landmarks'][15])
        self.assertTrue(held['valid'][15])
        self.assertGreater(held['controller_confidence'][15], 0.8)
        expired = f.process(skel(0.3, 0.1))
        self.assertFalse(expired['valid'][15])


if __name__ == '__main__':
    unittest.main()
