#!/usr/bin/env python2

import numpy as np
import rospy

from sensor_msgs.msg import JointState

from baxter_kinematics_pkg.srv import (
    SolvePositionIK,
    SolvePositionIKResponse,
    SolvePoseIK,
    SolvePoseIKResponse,
)

# Use URDF model for left arm because it matches real Baxter TF.
from baxter_kinematics_pkg.robots.baxter_left_urdf import create_baxter_left_arm

# Keep old right arm model for now unless you also make baxter_right_urdf.py.
from baxter_kinematics_pkg.robots.baxter_right_urdf import create_baxter_right_arm

from baxter_kinematics_pkg.core.ik import ik_position, ik_pose


def quaternion_to_rotation_matrix(q):
    x = q.x
    y = q.y
    z = q.z
    w = q.w

    norm = np.sqrt(x*x + y*y + z*z + w*w)

    if norm < 1e-12:
        return np.eye(3)

    x /= norm
    y /= norm
    z /= norm
    w /= norm

    return np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*z*w,         2*x*z + 2*y*w],
        [2*x*y + 2*z*w,         1 - 2*x*x - 2*z*z,     2*y*z - 2*x*w],
        [2*x*z - 2*y*w,         2*y*z + 2*x*w,         1 - 2*x*x - 2*y*y],
    ])


class BaxterIKServiceNode(object):
    def __init__(self):
        rospy.init_node("baxter_ik_service_node")

        self.left_robot = create_baxter_left_arm()
        self.right_robot = create_baxter_right_arm()

        # IMPORTANT:
        # Do not store only the latest /robot/joint_states message.
        # Baxter sometimes publishes gripper-only joint states, e.g.
        # name: ['r_gripper_l_finger_joint']
        #
        # Instead, accumulate the latest value for each joint name.
        self.joint_positions = {}
        self.received_any_joint_state = False

        self.joint_state_sub = rospy.Subscriber(
            "/robot/joint_states",
            JointState,
            self.joint_state_callback,
            queue_size=50,
        )

        self.position_service = rospy.Service(
            "/baxter_kinematics/solve_position_ik",
            SolvePositionIK,
            self.handle_position_ik,
        )

        self.pose_service = rospy.Service(
            "/baxter_kinematics/solve_pose_ik",
            SolvePoseIK,
            self.handle_pose_ik,
        )

        rospy.loginfo("Baxter IK service node started.")
        rospy.loginfo("Using URDF FK model for left arm.")
        rospy.loginfo("Services:")
        rospy.loginfo("  /baxter_kinematics/solve_position_ik")
        rospy.loginfo("  /baxter_kinematics/solve_pose_ik")

    def joint_state_callback(self, msg):
        self.received_any_joint_state = True

        for name, position in zip(msg.name, msg.position):
            self.joint_positions[name] = position

    def get_robot(self, arm):
        if arm == "left":
            return self.left_robot

        if arm == "right":
            return self.right_robot

        raise ValueError("arm must be 'left' or 'right'")

    def get_current_q(self, robot):
        if not self.received_any_joint_state:
            raise RuntimeError("No /robot/joint_states received yet.")

        missing = [
            name for name in robot.joint_names
            if name not in self.joint_positions
        ]

        if len(missing) > 0:
            raise RuntimeError(
                "Missing joint state for {}".format(", ".join(missing))
            )

        q = np.array(
            [self.joint_positions[name] for name in robot.joint_names],
            dtype=float
        )

        return q

    def make_solution_msg(self, robot, q):
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = list(robot.joint_names)
        msg.position = np.asarray(q, dtype=float).tolist()
        return msg

    def handle_position_ik(self, req):
        res = SolvePositionIKResponse()

        try:
            robot = self.get_robot(req.arm)
            q0 = self.get_current_q(robot)

            target_position = np.array([
                req.target.point.x,
                req.target.point.y,
                req.target.point.z,
            ], dtype=float)

            q_sol, success, error = ik_position(
                robot=robot,
                target_position=target_position,
                q0=q0,
                max_iters=300,
                tolerance=1e-4,
                step_size=0.5,
                damping=1e-3,
            )

            res.success = bool(success)
            res.error = float(error)
            res.solution = self.make_solution_msg(robot, q_sol)

            if success:
                res.message = "Position IK solved successfully."
            else:
                res.message = "Position IK did not fully converge."

            return res

        except Exception as e:
            res.success = False
            res.error = float("inf")
            res.message = str(e)
            return res

    def handle_pose_ik(self, req):
        res = SolvePoseIKResponse()

        try:
            robot = self.get_robot(req.arm)
            q0 = self.get_current_q(robot)

            T_target = np.eye(4)

            T_target[:3, 3] = np.array([
                req.target.pose.position.x,
                req.target.pose.position.y,
                req.target.pose.position.z,
            ], dtype=float)

            T_target[:3, :3] = quaternion_to_rotation_matrix(
                req.target.pose.orientation
            )

            q_sol, success, pos_error, ori_error = ik_pose(
                robot=robot,
                target_transform=T_target,
                q0=q0,
                max_iters=500,
                position_tolerance=1e-4,
                orientation_tolerance=1e-3,
                step_size=0.2,
                damping=1e-2,
                orientation_weight=0.5,
            )

            res.success = bool(success)
            res.position_error = float(pos_error)
            res.orientation_error = float(ori_error)
            res.solution = self.make_solution_msg(robot, q_sol)

            if success:
                res.message = "Pose IK solved successfully."
            else:
                res.message = "Pose IK did not fully converge."

            return res

        except Exception as e:
            res.success = False
            res.position_error = float("inf")
            res.orientation_error = float("inf")
            res.message = str(e)
            return res

    def spin(self):
        rospy.spin()


if __name__ == "__main__":
    node = BaxterIKServiceNode()
    node.spin()
