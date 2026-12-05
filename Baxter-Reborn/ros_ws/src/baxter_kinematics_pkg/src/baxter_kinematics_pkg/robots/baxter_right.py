# robots/baxter_right.py

import numpy as np
from baxter_kinematics_pkg.core.DH_data_structure import DHLink
from baxter_kinematics_pkg.core.robot_model import RobotModel


def create_baxter_right_arm():
    joint_names = [
        "right_s0",
        "right_s1",
        "right_e0",
        "right_e1",
        "right_w0",
        "right_w1",
        "right_w2",
    ]

    # Replace these with your Baxter DH table from the paper.
    dh_links = [
        DHLink(a=0.0, alpha=-np.pi / 2, d=0.27035, theta=0.0, name="right_s0"),
        DHLink(a=0.069, alpha=np.pi / 2, d=0.0, theta=np.pi / 2, name="right_s1"),
        DHLink(a=0.0, alpha=-np.pi / 2, d=0.36435, theta=0.0, name="right_e0"),
        DHLink(a=0.069, alpha=np.pi / 2, d=0.0, theta=0.0, name="right_e1"),
        DHLink(a=0.0, alpha=-np.pi / 2, d=0.37429, theta=0.0, name="right_w0"),
        DHLink(a=0.010, alpha=np.pi / 2, d=0.0, theta=0.0, name="right_w1"),
        DHLink(a=0.0, alpha=0.0, d=0.229525, theta=0.0, name="right_w2"),
    ]

    # Approximate Baxter joint limits.
    # You should replace these with the exact limits from the Baxter SDK/URDF.
    joint_limits = [
        (-1.7016, 1.7016),   # s0
        (-2.147, 1.047),     # s1
        (-3.0541, 3.0541),   # e0
        (-0.05, 2.618),      # e1
        (-3.059, 3.059),     # w0
        (-1.5707, 2.094),    # w1
        (-3.059, 3.059),     # w2
    ]

    q_home = np.array([
        0.0,
        -0.5,
        0.0,
        1.0,
        0.0,
        0.5,
        0.0,
    ])

    T_base = np.eye(4)
    T_tool = np.eye(4)

    return RobotModel(
        name="baxter_right_arm",
        dh_links=dh_links,
        joint_names=joint_names,
        joint_limits=joint_limits,
        q_home=q_home,
        T_base=T_base,
        T_tool=T_tool,
    )