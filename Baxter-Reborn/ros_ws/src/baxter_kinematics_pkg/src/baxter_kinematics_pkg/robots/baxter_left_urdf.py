# robots/baxter_left_urdf.py

import numpy as np

from urdf_parser_py.urdf import URDF

from baxter_kinematics_pkg.core.urdf_data_structure import URDFJoint
from baxter_kinematics_pkg.core.urdf_robot_model import URDFRobotModel
from baxter_kinematics_pkg.core.transform import transform_from_xyz_rpy


def _origin_xyz_rpy(urdf_joint):
    if urdf_joint.origin is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

    xyz = urdf_joint.origin.xyz
    rpy = urdf_joint.origin.rpy

    if xyz is None:
        xyz = [0.0, 0.0, 0.0]

    if rpy is None:
        rpy = [0.0, 0.0, 0.0]

    return xyz, rpy


def _origin_transform(urdf_joint):
    xyz, rpy = _origin_xyz_rpy(urdf_joint)
    return transform_from_xyz_rpy(xyz, rpy)


def _make_revolute_joint(urdf_joint):
    xyz, rpy = _origin_xyz_rpy(urdf_joint)

    axis = urdf_joint.axis
    if axis is None:
        axis = [0.0, 0.0, 1.0]

    lower = None
    upper = None

    if urdf_joint.limit is not None:
        lower = urdf_joint.limit.lower
        upper = urdf_joint.limit.upper

    return URDFJoint(
        name=urdf_joint.name,
        origin_xyz=xyz,
        origin_rpy=rpy,
        axis=axis,
        joint_type="R",
        lower=lower,
        upper=upper
    )


def create_baxter_left_arm():
    """
    Build left Baxter arm model directly from /robot_description.

    This matches Baxter's URDF chain:
        torso/base
        -> left_arm_mount
        -> left_s0 ... left_w2
        -> left_hand
        -> left_gripper_base
        -> left_gripper
    """
    robot_urdf = URDF.from_parameter_server()

    moving_joint_names = [
        "left_s0",
        "left_s1",
        "left_e0",
        "left_e1",
        "left_w0",
        "left_w1",
        "left_w2",
    ]

    base_fixed_joint_names = [
        "left_torso_arm_mount",
    ]

    tool_fixed_joint_names = [
        "left_hand",
        "left_gripper_base",
        "left_endpoint",
    ]

    T_base = np.eye(4)

    for fixed_name in base_fixed_joint_names:
        urdf_joint = robot_urdf.joint_map[fixed_name]
        T_base = np.dot(T_base, _origin_transform(urdf_joint))

    joints = []
    joint_limits = []

    for name in moving_joint_names:
        urdf_joint = robot_urdf.joint_map[name]
        joint = _make_revolute_joint(urdf_joint)

        joints.append(joint)
        joint_limits.append(joint.limit_tuple())

    T_tool = np.eye(4)

    for fixed_name in tool_fixed_joint_names:
        urdf_joint = robot_urdf.joint_map[fixed_name]
        T_tool = np.dot(T_tool, _origin_transform(urdf_joint))

    # Safe/default initial guess. This is not the robot coordinate origin.
    q_home = np.zeros(len(moving_joint_names))

    return URDFRobotModel(
        name="baxter_left_arm_urdf",
        joints=joints,
        joint_names=moving_joint_names,
        joint_limits=joint_limits,
        q_home=q_home,
        T_base=T_base,
        T_tool=T_tool
    )