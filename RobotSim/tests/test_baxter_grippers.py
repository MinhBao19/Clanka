from pathlib import Path
import mujoco
import numpy as np
import pytest

PATH = Path('assets/robots/baxter/baxter.xml')
@pytest.fixture
def robot():
    if not PATH.exists():
        pytest.skip('Baxter asset unavailable')
    m = mujoco.MjModel.from_xml_path(str(PATH))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,0)
    mujoco.mj_forward(m,d)
    return m,d

def test_baxter_gripper_home(robot):
    m,d=robot
    assert (m.njnt,m.nu,m.neq)==(19,17,2)
    q=d.qpos.copy()
    assert d.ncon==0
    for _ in range(2500): mujoco.mj_step(m,d)
    assert np.isfinite(d.qpos).all()
    assert np.max(np.abs(d.qpos-q))<.001

@pytest.mark.parametrize('side',['left','right'])
def test_baxter_gripper_motion(robot,side):
    m,d=robot
    a=m.actuator(side+'_gripper_position').id
    l=m.joint(side+'_gripper_l_finger_joint').qposadr[0]
    r=m.joint(side+'_gripper_r_finger_joint').qposadr[0]
    for target in [0.,.020833]:
        d.ctrl[a]=target
        for _ in range(1500): mujoco.mj_step(m,d)
        assert abs(d.qpos[l]-target)<.001
        assert abs(d.qpos[l]+d.qpos[r])<.001
        assert np.isfinite(d.qpos).all()
