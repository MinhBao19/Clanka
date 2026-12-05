#!/usr/bin/env python2

import argparse
import numpy as np
import rospy

from sensor_msgs.msg import JointState
from baxter_core_msgs.msg import EndpointState
from baxter_core_msgs.msg import JointCommand
from geometry_msgs.msg import PointStamped

from baxter_kinematics_pkg.robots.baxter_left_urdf import create_baxter_left_arm
from baxter_kinematics_pkg.srv import SolvePositionIK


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


def get_endpoint_xyz():
    msg = rospy.wait_for_message(
        "/robot/limb/left/endpoint_state",
        EndpointState
    )

    return np.array([
        msg.pose.position.x,
        msg.pose.position.y,
        msg.pose.position.z
    ], dtype=float)


def call_position_ik(target_xyz):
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

    return solve_ik("left", target)


def publish_joint_command(names, positions, duration, rate_hz):
    pub = rospy.Publisher(
        "/robot/limb/left/joint_command",
        JointCommand,
        queue_size=1
    )

    rospy.sleep(1.0)

    cmd = JointCommand()
    cmd.mode = JointCommand.POSITION_MODE
    cmd.names = list(names)
    cmd.command = list(positions)

    rate = rospy.Rate(rate_hz)
    start = rospy.Time.now()

    while not rospy.is_shutdown():
        elapsed = (rospy.Time.now() - start).to_sec()
        if elapsed > duration:
            break

        pub.publish(cmd)
        rate.sleep()


def print_q(robot, q):
    for name, value in zip(robot.joint_names, q):
        print("{}: {}".format(name, value))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dz", type=float, default=0.05,
                        help="Z offset in metres for IK motion test. Default: 0.05")
    parser.add_argument("--move", action="store_true",
                        help="Actually publish joint command to move robot.")
    parser.add_argument("--duration", type=float, default=3.0,
                        help="Command publish duration in seconds.")
    parser.add_argument("--rate", type=float, default=10.0,
                        help="Command publish rate in Hz.")
    args = parser.parse_args()

    rospy.init_node("run_baxter_fk_ik_tests")

    robot = create_baxter_left_arm()

    print("")
    print("=== 1. Current joint state in kinematic chain order ===")
    q_current = wait_for_complete_joint_state(robot)
    print_q(robot, q_current)

    print("")
    print("=== 2. FK vs endpoint_state ===")
    fk_pos = robot.fk(q_current)[:3, 3]
    endpoint_before = get_endpoint_xyz()

    print("FK position:")
    print(fk_pos)

    print("Endpoint position:")
    print(endpoint_before)

    print("FK - endpoint:")
    print(fk_pos - endpoint_before)

    print("FK error norm:")
    print(np.linalg.norm(fk_pos - endpoint_before))

    print("")
    print("=== 3. IK to current endpoint ===")
    res_current = call_position_ik(endpoint_before)

    print("IK success:")
    print(res_current.success)

    print("IK message:")
    print(res_current.message)

    if res_current.success:
        joint_map = dict(zip(res_current.solution.name, res_current.solution.position))
        q_ik_current = np.array([joint_map[name] for name in robot.joint_names], dtype=float)

        fk_ik_current = robot.fk(q_ik_current)[:3, 3]

        print("FK of IK-current solution:")
        print(fk_ik_current)

        print("Current target:")
        print(endpoint_before)

        print("IK-current FK error norm:")
        print(np.linalg.norm(fk_ik_current - endpoint_before))

        print("Joint delta from current q:")
        print(q_ik_current - q_current)

    print("")
    print("=== 4. IK to offset target ===")

    target_offset = endpoint_before.copy()
    target_offset[2] += args.dz

    print("Offset target:")
    print(target_offset)

    res_offset = call_position_ik(target_offset)

    print("IK success:")
    print(res_offset.success)

    print("IK message:")
    print(res_offset.message)

    if not res_offset.success:
        print("IK failed. Not moving.")
        return

    joint_map = dict(zip(res_offset.solution.name, res_offset.solution.position))
    q_ik_offset = np.array([joint_map[name] for name in robot.joint_names], dtype=float)

    fk_ik_offset = robot.fk(q_ik_offset)[:3, 3]

    print("")
    print("IK offset solution q:")
    print_q(robot, q_ik_offset)

    print("")
    print("FK of IK-offset solution:")
    print(fk_ik_offset)

    print("Target offset:")
    print(target_offset)

    print("IK-offset FK error:")
    print(fk_ik_offset - target_offset)

    print("IK-offset FK error norm:")
    print(np.linalg.norm(fk_ik_offset - target_offset))

    print("")
    print("Joint delta from current q:")
    print(q_ik_offset - q_current)

    if not args.move:
        print("")
        print("Dry run only. To actually move, run again with --move")
        return

    print("")
    print("=== 5. Publishing joint command ===")
    print("Publishing for {} seconds at {} Hz".format(args.duration, args.rate))

    publish_joint_command(
        res_offset.solution.name,
        res_offset.solution.position,
        args.duration,
        args.rate
    )

    rospy.sleep(0.5)

    endpoint_after = get_endpoint_xyz()

    print("")
    print("Endpoint before:")
    print(endpoint_before)

    print("Target:")
    print(target_offset)

    print("Endpoint after:")
    print(endpoint_after)

    print("Endpoint after - target:")
    print(endpoint_after - target_offset)

    print("Final endpoint error norm:")
    print(np.linalg.norm(endpoint_after - target_offset))


if __name__ == "__main__":
    main()
