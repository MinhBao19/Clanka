# examples/test_baxter_ik.py

import numpy as np

from baxter_kinematics_pkg.robots.baxter_left import create_baxter_left_arm
from baxter_kinematics_pkg.core.ik import ik_pose

def rot_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])

def main():
    robot = create_baxter_left_arm()

    q0 = robot.q_home.copy()

    print("Robot:", robot.name)
    print("DOF:", robot.dof)
    print("Joint names:", robot.joint_names)

    T_home = robot.fk(q0)
    print("Home end-effector pose:")
    print(T_home)


    print("\n--- Full pose IK test ---")

    T_target = T_home.copy()

    # Move target position slightly
    T_target[:3, 3] = T_home[:3, 3] + np.array([0.0, 0.0, 0.5])

    R_offset = rot_z(np.pi/10)

    T_target[:3, :3] = np.dot(T_home[:3, :3], R_offset)

    q_pose, pose_success, pos_error, ori_error = ik_pose(
        robot=robot,
        target_transform=T_target,
        q0=q0,
    )

    print("Pose IK success:", pose_success)
    print("Position error:", pos_error)
    print("Orientation error:", ori_error)
    print("Pose IK solution q:")
    print(q_pose)

    print("Pose IK final transform:")
    print(robot.fk(q_pose))


if __name__ == "__main__":
    main()