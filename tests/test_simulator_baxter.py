"""Real-model integration tests for GUI-stepped Baxter playback."""
import json
from pathlib import Path

import numpy as np
import pytest

from reasoning.__main__ import plan_request
from simulator.baxter import BaxterExecutor
from motion.kinematics import MotionIKError
from simulator.telemetry import RerunSink

SCENE=json.loads(Path('reasoning/demo_scene.json').read_text())


def run(engine):
    engine.play()
    for _ in range(5000):
        engine.tick()
        if engine.status!='running':
            return
    pytest.fail('Executor did not terminate')


def test_gui_executor_replays_real_joints_and_both_robot_arms(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path)
    e.load(plan_request(SCENE,'Move the glass to the coffee coaster.','offline'))
    initial=e.snapshot()['robot']['sample']['right']['positions_rad']
    run(e)
    assert e.status=='completed'
    assert e.validation()['simulated_motion_passed']
    assert e.validation()['robot_ik_checked']
    assert not e.validation()['collision_checked']
    assert len(e.snapshot()['robot']['links'])>40
    assert not np.allclose(initial,e.sample['right']['positions_rad'])
    assert e.backend.held is None
    assert (e.run_dir/'trajectory.json').is_file()
    events=[json.loads(line) for line in (e.run_dir/'events.jsonl').read_text().splitlines()]
    assert any(event['event']=='release_pose_snap' for event in events)
    assert [r['action'] for r in e.results]==['pick_up','move_to','release']


def test_pour_pause_fault_and_terminal_stop(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path)
    e.load(plan_request(SCENE,'Pour the can into the glass.','offline'))
    e.play();e.tick();e.pause()
    before=e.snapshot()['observation'];e.tick()
    assert e.snapshot()['observation']==before
    e.play();e.fault='drop'
    for _ in range(1000):
        e.tick()
        if e.status=='failed':break
    assert e.status=='failed'
    assert not e.validation()['simulated_motion_passed']
    assert e.validation()['liquid_transfer']=='unverifiable'
    with pytest.raises(ValueError):e.play()


def test_unreachable_plan_never_becomes_ready(tmp_path):
    scene=json.loads(json.dumps(SCENE));scene['objects'][0]['transform'][0][3]=1.05
    e=BaxterExecutor(scene,tmp_path)
    with pytest.raises(MotionIKError,match='unreachable'):
        e.load(plan_request(scene,'Move the glass to the coffee coaster.','offline'))
    assert e.status=='idle'
    assert e.plan is None


def test_rerun_contains_real_baxter_geometry_and_generated_voxels(tmp_path):
    import subprocess,sys
    e=BaxterExecutor(SCENE,tmp_path/'runs')
    e.load(plan_request(SCENE,'Move the glass to the coffee coaster.','offline'))
    sink=RerunSink(save=str(tmp_path/'full.rrd'))
    sink.log(e.snapshot())
    e.play()
    for _ in range(10):e.tick()
    sink.log(e.snapshot());sink.close()
    viewer=Path(sys.executable).with_name('rerun')
    subprocess.run([str(viewer),'rrd','verify',str(tmp_path/'full.rrd')],check=True,capture_output=True)
    data=subprocess.check_output([str(viewer),'rrd','print','-v',str(tmp_path/'full.rrd')],text=True)
    for path in ['/world/bodies/right','/geometry/','/world/objects/glass_1/voxels','/world/objects/bottle_1/voxels','/telemetry/baxter/right']:
        assert path in data
