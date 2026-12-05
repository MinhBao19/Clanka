# -*- coding: utf-8 -*-
# core/ik.py

import numpy as np
from baxter_kinematics_pkg.core.robot_model import RobotModel
from baxter_kinematics_pkg.core.jacobian import geometric_jacobian


def rotation_error_vector(R_current, R_target):
    """
    Approximate orientation error vector between current and target rotation.

    This gives a 3D angular error vector that can be used with the angular
    rows of the geometric Jacobian.
    """
    R_error = np.dot(R_target, R_current.T)

    error = 0.5 * np.array([
        R_error[2, 1] - R_error[1, 2],
        R_error[0, 2] - R_error[2, 0],
        R_error[1, 0] - R_error[0, 1],
    ])

    return error


def ik_position(
    robot,
    target_position,
    q0=None,
    max_iters=300,
    tolerance=1e-4,
    step_size=0.5,
    damping=1e-3,
):
    target_position = np.asarray(target_position, dtype=float)

    if q0 is None:
        q = robot.q_home.copy()
    else:
        q = np.asarray(q0, dtype=float).copy()

    for _ in range(max_iters):
        T_current = robot.fk(q)
        current_position = T_current[:3, 3]

        error = target_position - current_position
        error_norm = np.linalg.norm(error)

        if error_norm < tolerance:
            return q, True, error_norm

        J = geometric_jacobian(robot, q)
        J_pos = J[:3, :]

        A = np.dot(J_pos, J_pos.T) + damping * np.eye(3)
        dq = np.dot(J_pos.T, np.linalg.solve(A, error))

        q = q + step_size * dq
        q = robot.clamp_to_limits(q)

    final_error = np.linalg.norm(target_position - robot.fk(q)[:3, 3])
    return q, False, final_error


def ik_pose(
    robot,
    target_transform,
    q0=None,
    max_iters=500,
    position_tolerance=1e-4,
    orientation_tolerance=1e-3,
    step_size=0.3,
    damping=1e-2,
    orientation_weight=0.5,
):
    """
    Full pose IK.

    Solves for joint angles that reach both:
    - target position
    - target orientation

    Returns:
        q
        success
        final_position_error
        final_orientation_error
    """
    target_transform = np.asarray(target_transform, dtype=float)

    target_position = target_transform[:3, 3]
    target_rotation = target_transform[:3, :3]

    if q0 is None:
        q = robot.q_home.copy()
    else:
        q = np.asarray(q0, dtype=float).copy()

    for _ in range(max_iters):
        T_current = robot.fk(q)

        current_position = T_current[:3, 3]
        current_rotation = T_current[:3, :3]

        position_error = target_position - current_position
        orientation_error = rotation_error_vector(current_rotation, target_rotation)

        position_error_norm = np.linalg.norm(position_error)
        orientation_error_norm = np.linalg.norm(orientation_error)

        if (
            position_error_norm < position_tolerance
            and orientation_error_norm < orientation_tolerance
        ):
            return q, True, position_error_norm, orientation_error_norm

        J = geometric_jacobian(robot, q)

        pose_error = np.concatenate([
            position_error,
            orientation_weight * orientation_error,
        ])

        J_weighted = J.copy()
        J_weighted[3:, :] *= orientation_weight

        # Damped least-squares pseudo-inverse to find dq
        A = np.dot(J_weighted, J_weighted.T) + damping * np.eye(6)
        # Linalg to avoid directly inversing the A term which is messy
        # np.linalg.solve(A, pose_error) => A y = pose_error. Solve for y without inversing A.
        dq = np.dot(J_weighted.T, np.linalg.solve(A, pose_error))

        q = q + step_size * dq
        q = robot.clamp_to_limits(q)

    T_final = robot.fk(q)
    final_position_error = np.linalg.norm(target_position - T_final[:3, 3])
    final_orientation_error = np.linalg.norm(
        rotation_error_vector(T_final[:3, :3], target_rotation)
    )

    return q, False, final_position_error, final_orientation_error
