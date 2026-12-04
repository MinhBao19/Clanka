from unittest.mock import MagicMock
import pytest
from robotsim.communication.controller import ControllerManager

def test_ownership_and_sequence():
    engine=MagicMock()
    manager=ControllerManager(engine)
    token=manager.register("test","robot")["token"]
    with pytest.raises(ValueError): manager.register("other","robot")
    with pytest.raises(ValueError):
        with manager.manual("robot"): pass
    manager.dispatch(token,1,"joints",{"j":.2})
    with pytest.raises(ValueError): manager.dispatch(token,1,"joints",{"j":.3})
    manager.release(token)
    with manager.manual("robot"): pass
    engine.get_robot.return_value.hold_position.assert_called_once()

def test_expiration():
    manager=ControllerManager(MagicMock())
    token=manager.register("test","robot")["token"]
    manager.sessions[token]["deadline"]=0
    manager.expire()
    assert not manager.list()
    with pytest.raises(ValueError): manager.dispatch(token,1,"state")
