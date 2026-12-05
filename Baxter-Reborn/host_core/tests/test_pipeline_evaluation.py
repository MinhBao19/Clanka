"""Unit and recorded-data smoke tests for stage-labelled evaluation."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.pipeline_report import (
    _gap_interp, _derivatives, _lag, _raw_perception,
    _row_rms, build_pipeline_report,
)


class TestStageEvaluation(unittest.TestCase):
    def test_no_extrapolation_or_gap_bridging(self):
        t = [0, 0.2, 2.0, 2.2]
        x = [0, 1, 5, 6]
        grid = np.arange(-.2, 2.41, .2)
        result = _gap_interp(t, np.array(x)[:, None], grid, .5)[:, 0]
        self.assertTrue(np.isnan(result[0]))
        self.assertTrue(np.isnan(result[-1]))
        self.assertTrue(np.isnan(result[(np.abs(grid-1.0)).argmin()]))
        self.assertAlmostEqual(result[(np.abs(grid-.2)).argmin()], 1)

    def test_derivative_synthetic_linear(self):
        x = np.arange(40, dtype=float)*.2
        velocity, acceleration = _derivatives(3*x, 5, window=9)
        self.assertTrue(np.allclose(velocity[5:-5, 0], 3, atol=1e-7))
        self.assertTrue(np.allclose(acceleration[5:-5, 0], 0, atol=1e-7))

    def test_derivative_preserves_missing_data(self):
        x = np.arange(40, dtype=float)
        x[14:25] = np.nan
        v, a = _derivatives(x, 5)
        self.assertTrue(np.isnan(v[14:25]).all())
        self.assertTrue(np.isnan(a[14:25]).all())

    def test_per_row_rms_has_missing_values(self):
        data = np.array([[3.,4.],[np.nan,2.],[0,0]])
        values = _row_rms(data)
        self.assertAlmostEqual(values[0], np.sqrt(12.5))
        self.assertTrue(np.isnan(values[1]))
        self.assertEqual(values[2], 0)

    def test_lag_sign(self):
        t = np.arange(300)/5
        x = np.sin(.4*t)+.3*np.sin(2*t)
        y = np.r_[np.zeros(2),x[:-2]]
        self.assertAlmostEqual(_lag(x,y,5,1),.4,delta=.01)

    def test_raw_only_valid_triplets(self):
        class Sample:
            perception = (
                {'timestamp':0,'packet':{'arms':{'left':{'valid':True}},'landmarks':{
                    f'left_{k}':{'valid':True,'position':[i,0,0]}
                    for i,k in enumerate(['shoulder','elbow','wrist'])}}},
                {'timestamp':1,'packet':{'arms':{'left':{'valid':False}},'landmarks':{}}},
            )
        t, points = _raw_perception(Sample, 'left')
        self.assertEqual(len(t),1)
        self.assertEqual(points.shape,(1,3,3))

    def test_recording_integration_if_present(self):
        from evaluation.data.loader import load_experiment
        directory = Path(__file__).resolve().parents[1]/'data/experiments/2026-10-09_141915'
        if not directory.is_dir():
            self.skipTest('Recorded experiment not installed')
        experiment = load_experiment(directory)
        with tempfile.TemporaryDirectory() as tmp:
            report = build_pipeline_report(experiment,directory,Path(tmp),{
                'analysis_rate_hz':5, 'high_frequency_cutoff_hz':1,
                'pipeline_evaluation':{'maximum_interpolation_gap_seconds':.7}
            })
            self.assertEqual(report['limbs']['left']['counts']['valid_P3_commands'],1238)
            self.assertLess(report['limbs']['left']['08_command_tracking']['joint_difference_rad']['rmse'],.06)
            self.assertFalse(report['limbs']['right']['03_ocra_retargeting_accuracy']['fk_cartesian_validated'])
            self.assertTrue((Path(tmp)/'plots/06_acceleration/left_elbow_acceleration.png').is_file())
            self.assertTrue((Path(tmp)/'pipeline_metrics.json').is_file())
            json.loads((Path(tmp)/'pipeline_metrics.json').read_text())


if __name__ == '__main__':
    unittest.main()
