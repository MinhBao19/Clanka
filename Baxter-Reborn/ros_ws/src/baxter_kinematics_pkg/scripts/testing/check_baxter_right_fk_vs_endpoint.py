#!/usr/bin/env python2

import numpy as np
import rospy

from sensor_msgs.msg import JointState
from baxter_core_msgs.msg import EndpointState

from baxter_kinematics_pkg.robots.baxter_right_urdf import create_baxter_right_arm


def wait_for_complete_joint_state(robot):
    while not rospy.is_shutdown():
        msg = rospy.wait_for_message("/robot/joint_states", JointState)
        joint_map = dict(zip(msg.name, msg.position))

        missing = [name for name in robot.joint_names if name not in joint_map]

        if len(missing) == 0:
            q = np.array([joint_map[name] for name in robot.joint_names], dtype=float)
            return q

        print("Skipping incomplete joint_state. Missing:")
        print(missing)


def main():
    rospy.init_node("check_baxter_right_fk_vs_endpoint")

    robot = create_baxter_right_arm()

    q = wait_for_complete_joint_state(robot)

    endpoint_msg = rospy.wait_for_message(
        "/robot/limb/right/endpoint_state",
        EndpointState
    )

    T_fk = robot.fk(q)
    p_fk = T_fk[:3, 3]

    p_real = np.array([
        endpoint_msg.pose.position.x,
        endpoint_msg.pose.position.y,
        endpoint_msg.pose.position.z,
    ], dtype=float)

    print("")
    print("Joint order:")
    print(robot.joint_names)

    print("")
    print("Current q in kinematic chain order:")
    for name, value in zip(robot.joint_names, q):
        print("{}: {}".format(name, value))

    print("")
    print("Your right FK EE position:")
    print(p_fk)

    print("")
    print("Baxter right endpoint_state position:")
    print(p_real)

    print("")
    print("Position difference FK - endpoint_state:")
    print(p_fk - p_real)

    print("")
    print("Error norm:")
    print(np.linalg.norm(p_fk - p_real))

    print("")
    print("Your right FK transform:")
    print(T_fk)


if __name__ == "__main__":
    main()
