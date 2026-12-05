#!/usr/bin/env python2

import argparse
import math
import numpy as np
import rospy
import tf.transformations as tft

from sensor_msgs.msg import JointState
from baxter_core_msgs.msg import EndpointState
from baxter_core_msgs.msg import JointCommand
from geometry_msgs.msg import PointStamped
from geometry_msgs.msg import PoseStamped

from baxter_kinematics_pkg.robots.baxter_left_urdf import create_baxter_left_arm
from baxter_kinematics_pkg.robots.baxter_right_urdf import create_baxter_right_arm
from baxter_kinematics_pkg.srv import SolvePositionIK
from baxter_kinematics_pkg.srv import SolvePoseIK


def create_robot(arm):
    if arm == "left":
        return create_baxter_left_arm()
    elif arm == "right":
        return create_baxter_right_arm()
    else:
        raise ValueError("arm must be left or right")


def wait_for_complete_joint_state(robot):
    while not rospy.is_shutdown():
        msg = rospy.wait_for_message("/robot/joint_states", JointState)
        joint_map = dict(zip(msg.name, msg.position))

        missing = [name for name in robot.joint_names if name not in joint_map]

        if len(missing) == 0:
            return np.array([joint_map[name] for name in robot.joint_names], dtype=float)

        print("Skipping incomplete joint_state. Missing:")
        print(missing)


def get_endpoint(arm):
    msg = rospy.wait_for_message(
        "/robot/limb/{}/endpoint_state".format(arm),
        EndpointState
    )

    p = np.array([
        msg.pose.position.x,
        msg.pose.position.y,
        msg.pose.position.z
    ], dtype=float)

    q = np.array([
        msg.pose.orientation.x,
        msg.pose.orientation.y,
        msg.pose.orientation.z,
        msg.pose.orientation.w
    ], dtype=float)

    return p, q


def call_position_ik(arm, target_p):
    rospy.wait_for_service("/baxter_kinematics/solve_position_ik")

    proxy = rospy.ServiceProxy(
        "/baxter_kinematics/solve_position_ik",
        SolvePositionIK
    )

    target = PointStamped()
    target.header.frame_id = "base"
    target.point.x = target_p[0]
    target.point.y = target_p[1]
    target.point.z = target_p[2]

    return proxy(arm, target)


def call_pose_ik(arm, target_p, target_q):
    rospy.wait_for_service("/baxter_kinematics/solve_pose_ik")

    proxy = rospy.ServiceProxy(
        "/baxter_kinematics/solve_pose_ik",
        SolvePoseIK
    )

    target = PoseStamped()
    target.header.frame_id = "base"

    target.pose.position.x = target_p[0]
    target.pose.position.y = target_p[1]
    target.pose.position.z = target_p[2]

    target.pose.orientation.x = target_q[0]
    target.pose.orientation.y = target_q[1]
    target.pose.orientation.z = target_q[2]
    target.pose.orientation.w = target_q[3]

    return proxy(arm, target)


def publish_joint_command(arm, names, positions, duration, rate_hz):
    pub = rospy.Publisher(
        "/robot/limb/{}/joint_command".format(arm),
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
        if (rospy.Time.now() - start).to_sec() > duration:
            break

        pub.publish(cmd)
        rate.sleep()


def rotation_error_angle(q_actual, q_target):
    q_actual = np.asarray(q_actual, dtype=float)
    q_target = np.asarray(q_target, dtype=float)

    q_actual = q_actual / np.linalg.norm(q_actual)
    q_target = q_target / np.linalg.norm(q_target)

    q_err = tft.quaternion_multiply(
        q_target,
        tft.quaternion_inverse(q_actual)
    )

    q_err = q_err / np.linalg.norm(q_err)

    w = max(min(q_err[3], 1.0), -1.0)
    angle = 2.0 * math.acos(abs(w))

    return angle


def print_q(robot, q):
    for name, value in zip(robot.joint_names, q):
        print("{}: {}".format(name, value))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--arm", choices=["left", "right"], default="right")

    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--dz", type=float, default=0.0)

    parser.add_argument("--pose", action="store_true",
                        help="Use pose IK instead of position-only IK.")

    parser.add_argument("--droll", type=float, default=0.0,
                        help="Roll offset in degrees.")
    parser.add_argument("--dpitch", type=float, default=0.0,
                        help="Pitch offset in degrees.")
    parser.add_argument("--dyaw", type=float, default=0.0,
                        help="Yaw offset in degrees.")

    parser.add_argument("--move", action="store_true")
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--rate", type=float, default=10.0)

    args = parser.parse_args()

    rospy.init_node("run_baxter_arm_xyz_orientation_tests")

    arm = args.arm
    robot = create_robot(arm)

    print("")
    print("Testing arm:")
    print(arm)

    print("")
    print("=== Current joint state ===")
    q_current = wait_for_complete_joint_state(robot)
    print_q(robot, q_current)

    print("")
    print("=== Current endpoint ===")
    p_current, q_current_ee = get_endpoint(arm)

    print("Current position:")
    print(p_current)

    print("Current orientation quaternion [x, y, z, w]:")
    print(q_current_ee)

    print("")
    print("=== FK check ===")
    T_current = robot.fk(q_current)
    p_fk = T_current[:3, 3]

    print("FK position:")
    print(p_fk)

    print("Endpoint position:")
    print(p_current)

    print("FK - endpoint:")
    print(p_fk - p_current)

    print("FK position error norm:")
    print(np.linalg.norm(p_fk - p_current))

    target_p = p_current + np.array([args.dx, args.dy, args.dz], dtype=float)

    droll = math.radians(args.droll)
    dpitch = math.radians(args.dpitch)
    dyaw = math.radians(args.dyaw)

    q_delta = tft.quaternion_from_euler(droll, dpitch, dyaw)

    # Offset orientation in base/world frame.
    target_q = tft.quaternion_multiply(q_delta, q_current_ee)
    target_q = np.asarray(target_q, dtype=float)
    target_q = target_q / np.linalg.norm(target_q)

    print("")
    print("=== Target ===")
    print("Target position:")
    print(target_p)

    print("Target orientation quaternion [x, y, z, w]:")
    print(target_q)

    print("Position offset [dx, dy, dz]:")
    print([args.dx, args.dy, args.dz])

    print("Orientation offset degrees [roll, pitch, yaw]:")
    print([args.droll, args.dpitch, args.dyaw])

    if args.pose:
        print("")
        print("Calling POSE IK...")
        res = call_pose_ik(arm, target_p, target_q)
    else:
        print("")
        print("Calling POSITION IK...")
        res = call_position_ik(arm, target_p)

    print("IK success:")
    print(res.success)

    print("IK message:")
    print(res.message)

    if not res.success:
        print("IK failed. Not moving.")
        return

    joint_map = dict(zip(res.solution.name, res.solution.position))
    q_solution = np.array([joint_map[name] for name in robot.joint_names], dtype=float)

    print("")
    print("IK solution:")
    print_q(robot, q_solution)

    print("")
    print("Joint delta from current:")
    print(q_solution - q_current)

    T_sol = robot.fk(q_solution)
    p_sol = T_sol[:3, 3]

    print("")
    print("FK of IK solution position:")
    print(p_sol)

    print("Target position:")
    print(target_p)

    print("Position error:")
    print(p_sol - target_p)

    print("Position error norm:")
    print(np.linalg.norm(p_sol - target_p))

    if args.pose:
        q_sol = tft.quaternion_from_matrix(T_sol)

        print("")
        print("FK of IK solution orientation [x, y, z, w]:")
        print(q_sol)

        print("Target orientation [x, y, z, w]:")
        print(target_q)

        angle_error = rotation_error_angle(q_sol, target_q)

        print("Orientation angle error rad:")
        print(angle_error)

        print("Orientation angle error deg:")
        print(math.degrees(angle_error))

    if not args.move:
        print("")
        print("Dry run only. Add --move to publish the joint command.")
        return

    print("")
    print("=== Publishing joint command ===")

    publish_joint_command(
        arm,
        res.solution.name,
        res.solution.position,
        args.duration,
        args.rate
    )

    rospy.sleep(0.5)

    p_after, q_after = get_endpoint(arm)

    print("")
    print("Endpoint before:")
    print(p_current)

    print("Target position:")
    print(target_p)

    print("Endpoint after:")
    print(p_after)

    print("Endpoint after - target:")
    print(p_after - target_p)

    print("Final position error norm:")
    print(np.linalg.norm(p_after - target_p))

    if args.pose:
        angle_after = rotation_error_angle(q_after, target_q)

        print("")
        print("Target orientation:")
        print(target_q)

        print("Endpoint after orientation:")
        print(q_after)

        print("Final orientation error deg:")
        print(math.degrees(angle_after))


if __name__ == "__main__":
    main()
