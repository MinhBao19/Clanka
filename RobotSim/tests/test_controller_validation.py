from unittest.mock import MagicMock
import pytest
from robotsim.communication.controller import ControllerManager

@pytest.mark.parametrize('sequence,steps,values',[(True,1,{}),(-1,1,{}),(1,0,{}),(1,True,{}),(1,1,{'j':float('nan')}),(1,1,{'j':True})])
def test_invalid_command_does_not_mutate(sequence,steps,values):
    engine=MagicMock()
    manager=ControllerManager(engine)
    token=manager.register('test','robot')['token']
    with pytest.raises(ValueError):
        manager.dispatch(token,sequence,'joints',values,steps)
    engine.get_robot.return_value.set_joint_positions.assert_not_called()
    assert manager.sessions[token]['sequence']==-1
