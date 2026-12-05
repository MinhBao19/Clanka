#!/usr/bin/env python2

import numpy as np
import rospy

from sensor_msgs.msg import JointState
from baxter_core_msgs.msg import EndpointState

from baxter_kinematics_pkg.robots.baxter_left_urdf import create_baxter_left_arm

def main():
    rospy.init_node("check_baxter_fk_vs_endpoint")

    robot = create_baxter_left_arm()

    rospy.loginfo("Waiting for a complete /robot/joint_states message...")

    joint_msg = None
    while not rospy.is_shutdown():
        msg = rospy.wait_for_message("/robot/joint_states", JointState)
        joint_map = dict(zip(msg.name, msg.position))

        missing = [name for name in robot.joint_names if name not in joint_map]

        if len(missing) == 0:
            joint_msg = msg
            break

        print("Missing joints:", missing)
        print("Received names:", msg.name)

    rospy.loginfo("Waiting for /robot/limb/left/endpoint_state...")
    endpoint_msg = rospy.wait_for_message(
        "/robot/limb/left/endpoint_state",
        EndpointState
    )

    joint_map = dict(zip(joint_msg.name, joint_msg.position))

    q = np.array([joint_map[name] for name in robot.joint_names], dtype=float)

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
    print("Current q:")
    print(q)

    print("")
    print("Your FK EE position:")
    print(p_fk)

    print("")
    print("Baxter endpoint_state position:")
    print(p_real)

    print("")
    print("Position difference FK - endpoint_state:")
    print(p_fk - p_real)

    print("")
    print("Error norm:")
    print(np.linalg.norm(p_fk - p_real))

    print("")
    print("Your FK transform:")
    print(T_fk)


if __name__ == "__main__":
    main()
