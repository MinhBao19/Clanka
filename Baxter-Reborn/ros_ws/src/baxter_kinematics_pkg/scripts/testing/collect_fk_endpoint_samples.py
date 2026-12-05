#!/usr/bin/env python2

import numpy as np
import rospy
import baxter_interface

from baxter_core_msgs.msg import EndpointState
from baxter_kinematics_pkg.robots.baxter_left import create_baxter_left_arm


def get_sample(robot, limb):
    joint_angles = limb.joint_angles()

    q = np.array([joint_angles[name] for name in robot.joint_names], dtype=float)

    endpoint_msg = rospy.wait_for_message(
        "/robot/limb/left/endpoint_state",
        EndpointState
    )

    T_fk = robot.fk(q)
    p_fk = T_fk[:3, 3]

    p_real = np.array([
        endpoint_msg.pose.position.x,
        endpoint_msg.pose.position.y,
        endpoint_msg.pose.position.z,
    ], dtype=float)

    return q, p_fk, p_real


def main():
    rospy.init_node("collect_fk_endpoint_samples")

    robot = create_baxter_left_arm()
    limb = baxter_interface.Limb("left")

    print("")
    print("Records custom FK vs Baxter real endpoint.")
    print("Move the left arm to different safe poses, then press ENTER.")
    print("Press Ctrl+C to stop.")
    print("")

    sample_id = 0

    while not rospy.is_shutdown():
        raw_input("Move arm to a new pose, then press ENTER to record sample... ")

        q, p_fk, p_real = get_sample(robot, limb)
        diff = p_fk - p_real
        err = np.linalg.norm(diff)

        sample_id += 1

        print("")
        print("Sample {}".format(sample_id))
        print("q:")
        print(q)
        print("FK position:")
        print(p_fk)
        print("Real endpoint position:")
        print(p_real)
        print("Difference FK - real:")
        print(diff)
        print("Error norm:")
        print(err)
        print("")


if __name__ == "__main__":
    main()

