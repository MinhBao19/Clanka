"""Execution tests do not trust planner final_scene as measured feedback."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from simulator.engine import Executor, pose_error
from reasoning.__main__ import plan_request

SCENE = json.loads(Path('reasoning/demo_scene.json').read_text())


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.engine = Executor(SCENE, self.tmp.name)

    def load(self, command='Move the glass to the coffee coaster.'):
        result = plan_request(SCENE, command, 'offline')
        self.engine.load(result)
        return result

    def finish(self):
        self.engine.play()
        for _ in range(3000):
            self.engine.tick()
            if self.engine.status != 'running':
                break

    def test_place_observed_pose_and_disk_evidence(self):
        plan = self.load()
        original = copy.deepcopy(plan)
        self.finish()
        self.assertEqual(plan, original)
        self.assertEqual(self.engine.status, 'completed')
        self.assertTrue(self.engine.validation()['simulated_motion_passed'])
        self.assertFalse(self.engine.validation()['physical_task_validated'])
        events = [json.loads(line) for line in (self.engine.run_dir/'events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(e['event']=='completed' for e in events), 3)
        self.assertTrue(any(e['event']=='observed' for e in events))
        self.assertTrue((self.engine.run_dir/'validation.json').is_file())

    def test_multiple_sources_pour_is_not_liquid_success(self):
        self.load('Pour the bottle and can into the glass.')
        self.finish()
        self.assertEqual(self.engine.status, 'completed', self.engine.error)
        self.assertEqual(len(self.engine.results), 12)
        self.assertEqual(self.engine.validation()['liquid_transfer'], 'unverifiable')

    def test_drop_placement(self):
        self.load('Put the glass into the bin.')
        self.finish()
        self.assertTrue(self.engine.validation()['simulated_motion_passed'], self.engine.error)

    def test_stall_times_out_instead_of_claiming_success(self):
        self.load()
        self.engine.fault = 'stall'
        self.finish()
        self.assertEqual(self.engine.status, 'failed')
        self.assertIn('timeout', self.engine.error)
        self.assertFalse(self.engine.validation()['simulated_motion_passed'])

    def test_drop_fails_and_does_not_execute_release(self):
        self.load()
        self.engine.play()
        for _ in range(1000):
            self.engine.tick()
            if self.engine.backend.held:
                break
        self.engine.fault = 'drop'
        for _ in range(1000):
            self.engine.tick()
            if self.engine.status != 'running':
                break
        self.assertEqual(self.engine.status, 'failed')
        self.assertEqual(self.engine.results[-1]['status'], 'failed')
        self.assertEqual(self.engine.index, 1)

    def test_pause_and_stop_prevent_further_motion(self):
        self.load()
        self.engine.play()
        self.engine.tick()
        self.engine.pause()
        pose = copy.deepcopy(self.engine.backend.tool)
        self.engine.tick()
        self.assertEqual(pose, self.engine.backend.tool)
        self.engine.stop()
        with self.assertRaises(ValueError):
            self.engine.play()
        self.assertFalse(self.engine.validation()['simulated_motion_passed'])

    def test_camera_scene_requires_calibration(self):
        scene = copy.deepcopy(SCENE)
        scene['frame_id'] = 'camera'
        with self.assertRaisesRegex(ValueError, 'Calibrate'):
            self.engine.reset(scene)

    def test_invalid_sequence_unknown_objects_and_bounds_rejected(self):
        for actions in ([{'action':'release','object_id':'glass_1'}],
                        [{'action':'pick_up','object_id':'missing'}],
                        [{'action':'shell','object_id':'glass_1'}]):
            with self.assertRaises(ValueError):
                self.engine.load({'status':'success','actions':actions})
        plan = plan_request(SCENE, 'Move the glass to the coffee coaster.', 'offline')
        plan['actions'][1]['target_transform'][0][3] = 4
        with self.assertRaisesRegex(ValueError, 'workspace'):
            self.engine.load(plan)

    def test_disk_failure_stops_without_a_false_pass(self):
        from unittest.mock import patch
        self.load()
        self.engine.play()
        with patch('pathlib.Path.open', side_effect=OSError('disk full')):
            self.engine.tick()
        self.assertEqual(self.engine.status, 'failed')
        self.assertIn('disk full', self.engine.evidence_error)
        self.assertFalse(self.engine.validation()['simulated_motion_passed'])

    def test_rotation_half_turn_stays_rigid(self):
        import numpy as np
        from simulator.engine import interpolate
        start = np.eye(4)
        end = np.diag([-1., -1., 1., 1.])
        middle = np.array(interpolate(start, end, .5))
        self.assertAlmostEqual(np.linalg.det(middle[:3,:3]), 1)
        self.assertAlmostEqual(pose_error(start, middle)[1], 3.141592653589793/2)

    def test_slow_visualization_is_not_on_the_execution_thread(self):
        from simulator.__main__ import Application
        class Sink:
            def log(self, state):
                raise AssertionError('Execution must not call the sink synchronously')
        app = Application(self.engine, Sink())
        self.load()
        self.engine.play()
        # Bound the loop using its stop event, without sleeps or network.
        from unittest.mock import patch
        with patch.object(app.stop, 'is_set', side_effect=[False,False,False,False,True]), patch.object(app.wake,'wait'), patch('simulator.__main__.time.monotonic',side_effect=[0,.05,.05,.1,.1]):
            app.loop()
        self.assertAlmostEqual(self.engine.sim_time, .1)
        self.assertEqual(app.frames.qsize(), 1)
        self.assertEqual(app.dropped_visualization_samples, 1)

    def test_rerun_display_switches_clear_stale_geometry_without_moving_objects(self):
        from simulator.telemetry import RerunSink
        import rerun as rr
        class Recording:
            def __init__(self):
                self.items = []
            def log(self, path, value):
                self.items.append((path,value))
            def set_time(self, *args, **kwargs):
                pass
            def flush(self, **kwargs):
                pass
        sink = RerunSink.__new__(RerunSink)
        sink.recording, sink.run, sink.display = Recording(), None, None
        self.load()
        self.engine.play()
        for _ in range(200):
            self.engine.tick()
            if self.engine.index == 1:
                self.engine.tick()
                break
        snapshot = self.engine.snapshot()
        snapshot['display'] = dict(show_labels=True,show_targets=True,show_path=True)
        before = copy.deepcopy(snapshot['observation'])
        sink.log(snapshot)
        self.assertTrue(any(path=='world/intention' and isinstance(item,rr.Transform3D) for path,item in sink.recording.items))
        sink.recording.items.clear()
        snapshot['display'] = dict(show_labels=False,show_targets=False,show_path=False)
        sink.log(snapshot)
        self.assertTrue(any(path=='world' and isinstance(item,rr.Clear) for path,item in sink.recording.items))
        self.assertFalse(any(path in ('world/intention','world/tool_path') and not isinstance(item,rr.Clear) for path,item in sink.recording.items))
        self.assertEqual(before, snapshot['observation'])

    def test_object_tool_offset_and_orientation_are_preserved(self):
        self.load('Pour the bottle into the glass.')
        self.finish()
        target = SCENE['objects'][2]['transform']
        actual = self.engine.backend.objects['bottle_1']['transform']
        p,a = pose_error(actual,target)
        self.assertLess(p,1e-6)
        self.assertLess(a,1e-6)


if __name__ == '__main__':
    unittest.main()
