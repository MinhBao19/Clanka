"""Validated semantic profiles; no model-specific assumptions in dispatch."""
from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field

class EndEffector(BaseModel):
    model_config = ConfigDict(extra='forbid')
    body: str
    group: str
    actuator: str | None = None
    open_control: float | None = None
    closed_control: float | None = None

class Profile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    architecture: str = 'generic'
    groups: dict[str, list[str]] = Field(default_factory=dict)
    end_effectors: dict[str, EndEffector] = Field(default_factory=dict)

    def validate_robot(self, robot):
        from .commands import validate_actuator_control
        for name, joints in self.groups.items():
            if not joints or len(set(joints)) != len(joints) or not set(joints) <= set(robot.controllable_joint_names):
                raise ValueError(f'Invalid position group: {name}')
        for name, tool in self.end_effectors.items():
            if tool.body not in robot.body_names or tool.group not in self.groups:
                raise ValueError(f'Invalid end effector: {name}')
            if tool.actuator is not None:
                actuator = robot.metadata.get_actuator(tool.actuator)
                validate_actuator_control(actuator, tool.open_control)
                validate_actuator_control(actuator, tool.closed_control)
            elif tool.open_control is not None or tool.closed_control is not None:
                raise ValueError('Gripper controls require an actuator')
        return self

def load_profile(robot, root=Path('configs/robot_profiles')):
    # Instance names are validated by scene configuration; never accept arbitrary paths.
    if Path(robot.name).name != robot.name:
        raise ValueError('Invalid robot name')
    path = root / (robot.name + '.yaml')
    if path.is_file():
        profile = Profile.model_validate(yaml.safe_load(path.read_text()))
    else:
        joints = list(robot.controllable_joint_names)
        profile = Profile(groups={'all': joints} if joints else {})
    return profile.validate_robot(robot)

def describe(robot, profile):
    return {'name': robot.name, **profile.model_dump(),
            'position_joints': list(robot.controllable_joint_names),
            'actuators': {a.name: {'capability': a.capability.value, 'control_range': a.control_range,
                                  'joint': a.joint_name} for a in robot.metadata.actuators},
            'modes': ['joint_position', 'native_actuator', 'hold'] + (['cartesian_pose'] if profile.end_effectors else []),
            'collision_aware': False}
