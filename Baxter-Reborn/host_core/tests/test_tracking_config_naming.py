"""Check new semantic YAML names without changing v2.0 runtime attributes."""
from pathlib import Path
import tempfile
import unittest
import yaml

from controller.controller_config import load_controller_config

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / 'config' / 'controller_gazebo_tracking_v1.yaml'
OLD = ROOT / 'config' / 'controller.yaml'


class TrackingConfigNamingTests(unittest.TestCase):
    def test_new_aliases_and_geometry_only_settings(self):
        cfg = load_controller_config(NEW)
        self.assertEqual(cfg.schema_version, '2.1')
        self.assertAlmostEqual(cfg.human_arm_preprocessor.smoothing_alpha, 0.35)
        self.assertAlmostEqual(cfg.retargeting_cost.weights.velocity, 0.12)
        self.assertEqual(cfg.retargeting_cost.weights.orientation, 0.0)
        self.assertTrue(all(v == 0.30 for v in cfg.retargeting_cost.maximum_joint_step))
        self.assertTrue(all(v == 0.10 for v in cfg.robot_state_control.maximum_measured_joint_step))
        self.assertTrue(all(v == 2.0 for v in cfg.acceptance.maximum_output_joint_step))

    def test_legacy_yaml_still_works(self):
        cfg = load_controller_config(OLD)
        self.assertTrue(cfg.retargeting_cost.maximum_joint_step.size == 7)

    def test_both_new_and_old_names_are_rejected(self):
        data = yaml.safe_load(NEW.read_text())
        data['retargeting_cost']['soft_joint_step_threshold_rad'] = [0.5] * 7
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', dir=ROOT/'config') as temp:
            yaml.safe_dump(data,temp)
            temp.flush()
            with self.assertRaises(ValueError):
                load_controller_config(temp.name)

if __name__ == '__main__':
    unittest.main()
