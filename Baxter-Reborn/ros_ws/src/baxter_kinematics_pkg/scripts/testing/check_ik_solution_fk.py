#!/usr/bin/env python2

import numpy as np
import rospy

from baxter_kinematics_pkg.robots.baxter_left_urdf import create_baxter_left_arm

rospy.init_node("check_ik_solution_fk")

robot = create_baxter_left_arm()

# Replace these with the IK result in order:
# left_s0, left_s1, left_e0, left_e1, left_w0, left_w1, left_w2
q_solution = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
], dtype=float)

target = np.array([0.620, 0.197, 0.120], dtype=float)

T = robot.fk(q_solution)
p = T[:3, 3]

print("Joint order:")
print(robot.joint_names)

print("")
print("FK position from IK solution:")
print(p)

print("")
print("Target:")
print(target)

print("")
print("Error:")
print(p - target)

print("")
print("Error norm:")
print(np.linalg.norm(p - target))
