# core/jacobian.py

import numpy as np


def geometric_jacobian(robot, q):
    q = np.asarray(q, dtype=float)

    T_ee = robot.fk(q)
    p_e = T_ee[:3, 3]

    J = np.zeros((6, robot.dof))

    # URDF-style robot model
    if hasattr(robot, "joint_frames"):
        frames, axes = robot.joint_frames(q)

        for i in range(robot.dof):
            T_i = frames[i]

            axis_local = np.asarray(axes[i], dtype=float)
            z_i = np.dot(T_i[:3, :3], axis_local)
            p_i = T_i[:3, 3]

            J[:3, i] = np.cross(z_i, p_e - p_i)
            J[3:, i] = z_i

        return J

    # Old DH-style robot model
    frames = robot.all_frames(q, include_tool=True)

    for i in range(robot.dof):
        T_i = frames[i]

        z_i = T_i[:3, 2]
        p_i = T_i[:3, 3]

        link = robot.dh_links[i]

        if link.joint_type == "R":
            J[:3, i] = np.cross(z_i, p_e - p_i)
            J[3:, i] = z_i

        elif link.joint_type == "P":
            J[:3, i] = z_i
            J[3:, i] = np.zeros(3)

    return J