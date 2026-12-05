#!/usr/bin/env python2

import numpy as np
import rospy

from geometry_msgs.msg import PointStamped
from baxter_kinematics_pkg.srv import SolvePositionIK
from baxter_kinematics_pkg.robots.baxter_left_urdf import create_baxter_left_arm


def main():
    rospy.init_node("test_custom_ik_service")

    robot = create_baxter_left_arm()

    target_xyz = np.array([0.620, 0.197, 0.110], dtype=float)

    rospy.wait_for_service("/baxter_kinematics/solve_position_ik")
    solve_ik = rospy.ServiceProxy(
        "/baxter_kinematics/solve_position_ik",
        SolvePositionIK
    )

    target = PointStamped()
    target.header.frame_id = "base"
    target.point.x = target_xyz[0]
    target.point.y = target_xyz[1]
    target.point.z = target_xyz[2]

    res = solve_ik("left", target)

    print("")
    print("IK success:")
    print(res.success)

    print("")
    print("IK message:")
    print(res.message)

    print("")
    print("Returned joint names:")
    print(res.solution.name)

    print("")
    print("Returned joint positions:")
    print(res.solution.position)

    if not res.success:
        return

    joint_map = dict(zip(res.solution.name, res.solution.position))
    q = np.array([joint_map[name] for name in robot.joint_names], dtype=float)

    T = robot.fk(q)
    p = T[:3, 3]

    print("")
    print("q in model order:")
    for name, value in zip(robot.joint_names, q):
        print("{}: {}".format(name, value))

    print("")
    print("FK of IK solution:")
    print(p)

    print("")
    print("Target:")
    print(target_xyz)

    print("")
    print("Error:")
    print(p - target_xyz)

    print("")
    print("Error norm:")
    print(np.linalg.norm(p - target_xyz))


if __name__ == "__main__":
    main()
