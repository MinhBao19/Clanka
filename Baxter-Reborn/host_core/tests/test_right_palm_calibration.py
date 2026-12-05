"""Regression tests for configurable right-palm calibration conventions."""
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from controller.controller_config import (
    HandOrientationCalibrationConfig, load_controller_config,
)
from controller.controller_pipeline import ControllerPipeline

ROOT = Path(__file__).resolve().parents[1]


def make_packet(rotation):
    return {'hands': {side: {'valid': True, 'orientation': {
        'valid': True, 'rotation_matrix': rotation.tolist(),
    }} for side in ('left', 'right')}}


class PalmCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_controller_config(ROOT / 'config' / 'controller.yaml')
        self.pipeline = ControllerPipeline.__new__(ControllerPipeline)
        self.pipeline.config = self.cfg
        self.R = Rotation.from_euler('xyz', [35, 55, -25], degrees=True).as_matrix()
        self.packet = make_packet(self.R)

    def _run(self, mode):
        self.pipeline.config = replace(self.cfg, hand_orientation_calibration={
            'left': HandOrientationCalibrationConfig('none'),
            'right': HandOrientationCalibrationConfig(mode),
        })
        return self.pipeline._extract_hand_rotation(self.packet, 'right')

    def test_world_z_mode_preserves_previous_correction(self):
        self.assertTrue(np.allclose(self._run('world_z_180'), np.diag([-1., -1., 1.]) @ self.R))

    def test_local_x_flips_normal_but_preserves_hand_forward(self):
        result = self._run('local_x_180')
        self.assertTrue(np.allclose(result[:, 0], self.R[:, 0]))
        self.assertTrue(np.allclose(result[:, 1:], -self.R[:, 1:]))
        self.assertTrue(np.allclose(result.T @ result, np.eye(3), atol=1e-9))
        self.assertAlmostEqual(np.linalg.det(result), 1.0)

    def test_local_z_differs_from_world_z_for_tilted_palm(self):
        local = self._run('local_z_180')
        world = self._run('world_z_180')
        self.assertTrue(np.allclose(local, self.R @ np.diag([-1., -1., 1.])))
        self.assertGreater(np.linalg.norm(local - world), 0.1)

    def test_none_does_not_change_orientation(self):
        self.assertTrue(np.allclose(self._run('none'), self.R))
        self.assertTrue(np.allclose(self.pipeline._extract_hand_rotation(self.packet, 'left'), self.R))

    def test_both_yaml_configs_load(self):
        for name in ('controller.yaml', 'controller_gazebo_tracking_v1.yaml'):
            with self.subTest(name=name):
                cfg = load_controller_config(ROOT / 'config' / name)
                self.assertEqual(cfg.hand_orientation_calibration['left'].mode, 'none')
                self.assertIn(cfg.hand_orientation_calibration['right'].mode, {'world_z_180', 'local_x_180', 'local_z_180', 'none'})


if __name__ == '__main__':
    unittest.main()
