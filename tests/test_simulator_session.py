"""Persistent action outcomes and responsive asynchronous planning."""
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from simulator.baxter import BaxterExecutor
from simulator.__main__ import Application
from reasoning.__main__ import plan_request

SCENE=json.loads(Path('reasoning/demo_scene.json').read_text())


def execute(engine, command):
    plan=plan_request(engine.current_scene(),command,'offline')
    previous=engine.sample['right']['positions_rad']
    engine.load(plan)
    np.testing.assert_allclose(engine.trajectory['samples'][0]['right']['positions_rad'],previous)
    engine.play()
    for _ in range(5000):
        engine.tick()
        if engine.status!='running':break
    assert engine.status=='completed',engine.error
    assert engine.validation()['simulated_motion_passed']
    return plan


def test_sequential_placement_duplicate_warning_disposal(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path)
    execute(e,'Move the glass to the coffee coaster.')
    time1=e.sim_time;pose1=e.backend.observe();oldrun=e.run_id
    assert e.backend.objects['glass_1']['on_target_id']=='coaster_1'
    with pytest.raises(ValueError,match='already done'):
        e.load(plan_request(e.current_scene(),'Move the glass to the coffee coaster.','offline'))
    assert e.backend.observe()==pose1
    assert e.run_id==oldrun
    execute(e,'Put the glass into the bin.')
    assert e.backend.objects['glass_1']['inside_target_id']=='bin_1'
    assert e.backend.objects['glass_1']['on_target_id'] is None
    assert e.sim_time>time1 and e.run_id!=oldrun
    assert len(list(tmp_path.glob('*/manifest.json')))==2


def test_separate_pours_and_empty_source_warning(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path)
    execute(e,'Pour the can into the glass.')
    execute(e,'Pour the bottle into the glass.')
    assert e.backend.objects['can_1']['poured_into_target_id']=='glass_1'
    assert e.backend.objects['bottle_1']['poured_into_target_id']=='glass_1'
    with pytest.raises(ValueError,match='already done'):
        e.load(plan_request(e.current_scene(),'Pour the can into the glass.','offline'))
    result=plan_request(e.current_scene(),'Pour the can onto the coffee coaster.','offline')
    assert result['status']=='no_plan'
    with pytest.raises(ValueError):e.load(result)


def test_multi_object_command_from_current_scene(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path)
    execute(e,'Move the glass and bottle and trash into the bin.')
    assert len(e.results)==9
    for name in ['glass_1','bottle_1','trash_1']:
        assert e.backend.objects[name]['inside_target_id']=='bin_1'


def test_completed_state_survives_restart(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path/'runs')
    execute(e,'Move the glass to the coffee coaster.')
    checkpoint=tmp_path/'session.json';e.save_session(checkpoint)
    restored=BaxterExecutor(SCENE,tmp_path/'runs');restored.restore_session(checkpoint)
    assert restored.current_scene()==e.current_scene()
    np.testing.assert_allclose(restored.sample['right']['positions_rad'],e.sample['right']['positions_rad'])
    with pytest.raises(ValueError,match='already done'):
        restored.load(plan_request(restored.current_scene(),'Move the glass to the coffee coaster.','offline'))
    execute(restored,'Put the glass into the bin.')


def test_stopped_held_command_resumes_without_replaying_completed_actions(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path)
    e.load(plan_request(e.current_scene(),'Move the glass to the coffee coaster.','offline'));e.play()
    for _ in range(1000):
        e.tick()
        if e.index==1:break
    e.stop();pose=e.backend.observe();cursor=e.cursor
    checkpoint=tmp_path/'session.json';e.save_session(checkpoint)
    restored=BaxterExecutor(SCENE,tmp_path);restored.restore_session(checkpoint)
    assert restored.backend.observe()==pose
    assert restored.cursor==cursor
    restored.play()
    for _ in range(1000):
        restored.tick()
        if restored.status!='running':break
    assert restored.status=='completed'
    assert [r['action'] for r in restored.results].count('pick_up')==1


def test_slow_planner_leaves_control_lock_available_and_stop_cancels_result(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path);app=Application(e)
    entered=threading.Event();release=threading.Event();finished=threading.Event()
    def slow(*args):
        entered.set();release.wait(2)
        try:return plan_request(*args)
        finally:finished.set()
    with patch('simulator.__main__.plan_request',side_effect=slow):
        app.request_plan('Move the glass to the coffee coaster.','offline')
        assert entered.wait(1)
        assert app.planning
        assert e.lock.acquire(timeout=.1)
        try:app.plan_generation+=1;app.planning=False;e.stop()
        finally:e.lock.release()
        release.set();assert finished.wait(2)
    assert e.plan is None


def test_rejected_async_plan_produces_warning(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path);execute(e,'Move the glass to the coffee coaster.')
    app=Application(e);app.request_plan('Move the glass to the coffee coaster.','offline')
    assert app.wake.wait(3)
    assert not app.planning
    assert 'already done' in app.warning['message']


def test_corrupt_checkpoint_is_rejected_without_scene_reset(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path/'runs')
    execute(e,'Move the glass to the coffee coaster.')
    checkpoint=tmp_path/'session.json';e.save_session(checkpoint)
    state=json.loads(checkpoint.read_text());state['sim_time']+=1
    checkpoint.write_text(json.dumps(state))
    with pytest.raises(ValueError,match='integrity'):
        e.restore_session(checkpoint)
    assert e.backend.objects['glass_1']['on_target_id']=='coaster_1'


def test_duplicate_inflight_plan_is_rejected(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path);app=Application(e)
    app.planning=True
    with pytest.raises(ValueError,match='already being planned'):
        app.request_plan('Put the glass into the bin.','offline')


def test_checkpoint_cannot_switch_robot_arm(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path/'runs',arm='right')
    checkpoint=tmp_path/'session.json';e.save_session(checkpoint)
    restored=BaxterExecutor(SCENE,tmp_path/'runs',arm='left')
    with pytest.raises(ValueError,match='arm changed'):
        restored.restore_session(checkpoint)


def test_occupied_support_cannot_move_without_its_contents(tmp_path):
    e=BaxterExecutor(SCENE,tmp_path)
    execute(e,'Move the glass to the coffee coaster.')
    plan=plan_request(e.current_scene(),'Put the coffee coaster into the bin.','offline')
    before=e.backend.observe()
    with pytest.raises(ValueError,match='occupied'):
        e.load(plan)
    assert e.backend.observe()==before
