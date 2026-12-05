#!/usr/bin/env python2

import rospy
import numpy as np

from geometry_msgs.msg import PointStamped
from baxter_core_msgs.msg import JointCommand
from baxter_core_msgs.msg import EndpointState
from baxter_kinematics_pkg.srv import SolvePositionIK


def main():
    rospy.init_node("move_custom_ik_once")

    endpoint = rospy.wait_for_message(
        "/robot/limb/left/endpoint_state",
        EndpointState
    )

    current = np.array([
        endpoint.pose.position.x,
        endpoint.pose.position.y,
        endpoint.pose.position.z
    ], dtype=float)

    # Visible but still controlled test: +5 cm in z
    target_xyz = current.copy()
    target_xyz[2] += 0.05

    print("Current endpoint:")
    print(current)

    print("Target endpoint:")
    print(target_xyz)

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

    print("IK success:", res.success)
    print("IK message:", res.message)

    if not res.success:
        return

    print("Command names:")
    print(res.solution.name)

    print("Command positions:")
    print(res.solution.position)

    pub = rospy.Publisher(
        "/robot/limb/left/joint_command",
        JointCommand,
        queue_size=1
    )

    rospy.sleep(1.0)

    cmd = JointCommand()
    cmd.mode = JointCommand.POSITION_MODE
    cmd.names = list(res.solution.name)
    cmd.command = list(res.solution.position)

    rate = rospy.Rate(10)

    print("Publishing command for 3 seconds...")
    start = rospy.Time.now()

    while not rospy.is_shutdown():
        if (rospy.Time.now() - start).to_sec() > 3.0:
            break

        pub.publish(cmd)
        rate.sleep()

    print("Done. Check endpoint_state now.")


if __name__ == "__main__":
    main()
