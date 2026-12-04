from types import SimpleNamespace
import pytest
from robotsim.robots.semantics import Profile, load_profile

def robot():
    return SimpleNamespace(name='test',controllable_joint_names=('j1','j2'),body_names=('tip',))

def test_default_profile(tmp_path):
    assert load_profile(robot(),tmp_path).groups == {'all':['j1','j2']}

@pytest.mark.parametrize('joints',[[],['j1','j1'],['unknown']])
def test_invalid_group(joints):
    with pytest.raises(ValueError): Profile(groups={'arm':joints}).validate_robot(robot())

def test_invalid_tool():
    with pytest.raises(ValueError): Profile.model_validate({'groups':{'arm':['j1']},'end_effectors':{'tip':{'body':'missing','group':'arm'}}}).validate_robot(robot())
