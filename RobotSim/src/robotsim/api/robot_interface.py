from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from typing import Literal, Annotated
from robotsim.robots.semantics import load_profile, describe
from .serialization import to_jsonable
from .kinematics_schemas import PoseRequest

class SemanticCommand(BaseModel):
    model_config = ConfigDict(extra='forbid')
    operation: Literal['positions','pose','gripper','hold','native_actuator']
    group: str | None = None
    end_effector: str | None = None
    values: dict[str, Annotated[FiniteFloat, Field(strict=True)]] = Field(default_factory=dict,max_length=256)
    target: PoseRequest | None = None
    opening: Annotated[FiniteFloat, Field(strict=True,ge=0,le=1)] | None = None
    token: str | None = None
    sequence: Annotated[int, Field(strict=True,ge=0,le=2**53-1)] | None = None

def router(engine, manager):
    r = APIRouter(prefix='/api/v1/robots/{name}/interface')
    @r.get('')
    def capabilities(name: str):
        robot = engine.get_robot(name)
        return describe(robot, load_profile(robot))
    @r.get('/groups/{group}/state')
    def group_state(name: str, group: str):
        robot = engine.get_robot(name)
        profile = load_profile(robot)
        if group not in profile.groups: raise HTTPException(404,'Unknown group')
        state = robot.get_state()
        return to_jsonable({'time':state.time,'joints':{j:state.joints[j] for j in profile.groups[group]}})
    @r.post('/command')
    def command(name: str, cmd: SemanticCommand):
        with manager.lock:
            manager.expire()
            if cmd.token is not None:
                session = manager.sessions.get(cmd.token)
                if session is None or session['robot'] != name or cmd.sequence is None or cmd.sequence <= session['sequence']:
                    raise HTTPException(409,'Invalid session or sequence')
            elif name in manager.owners or cmd.sequence is not None:
                raise HTTPException(409,'Command authority unavailable')
            robot = engine.get_robot(name)
            profile = load_profile(robot)
            values = cmd.values
            operation = 'joints'
            with engine._lock:
                if cmd.operation == 'positions':
                    if not values or cmd.group not in profile.groups or not set(values) <= set(profile.groups[cmd.group]):
                        raise ValueError('Invalid group targets')
                elif cmd.operation == 'pose':
                    tool = profile.end_effectors.get(cmd.end_effector)
                    if tool is None or cmd.target is None: raise ValueError('End effector and target required')
                    result = robot.inverse_kinematics(tool.body,cmd.target.to_pose(),joint_names=profile.groups[tool.group])
                    if not result.success: raise HTTPException(422,'IK did not converge')
                    values = dict(result.joint_positions)
                elif cmd.operation == 'gripper':
                    tool = profile.end_effectors.get(cmd.end_effector)
                    if tool is None or tool.actuator is None or cmd.opening is None: raise ValueError('Unsupported gripper')
                    operation = 'actuators'
                    values = {tool.actuator:tool.closed_control + cmd.opening*(tool.open_control-tool.closed_control)}
                elif cmd.operation == 'native_actuator':
                    operation = 'actuators'
                    if not values: raise ValueError('Empty actuator command')
                else:
                    operation = 'hold'; values = None
                if cmd.token is not None:
                    return to_jsonable(manager.dispatch(cmd.token,cmd.sequence,operation,values))
                if operation == 'joints': robot.set_joint_positions(values)
                elif operation == 'actuators': robot.set_actuator_controls(values)
                else: robot.hold_position()
                return {'accepted':True,'state':to_jsonable(robot.get_state())}
    return r
