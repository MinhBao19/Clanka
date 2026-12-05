# core/transform.py

import numpy as np

def rotation_x_homogeneous(alpha):
    cos = np.cos(alpha);
    sin = np.sin(alpha);

    Transform = np.eye(4)

    Transform[1,1] = cos
    Transform[1,2] = -sin
    Transform[2,1] = sin
    Transform[2,2] = cos

    return Transform

def rotation_z_homogeneous(theta):
    cos = np.cos(theta);
    sin = np.sin(theta);

    Transform = np.eye(4)

    Transform[0,0] = cos
    Transform[0,1] = -sin
    Transform[1,0] = sin
    Transform[1,1] = cos

    return Transform

def transform_x(a):
    Transform = np.eye(4)
    Transform[0,3] = a
    return Transform

def transform_z(d):
    Transform = np.eye(4)
    Transform[2,3] = d
    return Transform

def dh_transform(a, alpha, d, theta):
    return np.dot(
        np.dot(
            np.dot(rotation_z_homogeneous(theta), transform_z(d)),
            transform_x(a)
        ),
        rotation_x_homogeneous(alpha)
    )

def make_transform(R=None,p=None):
    Transform = np.eye(4)

    if R is not None:
        Transform[:3, :3] = R
    
    if p is not None:
        Transform[:3, 3] = p

    return Transform

def rotation_y_homogeneous(beta):
    c = np.cos(beta)
    s = np.sin(beta)

    T = np.eye(4)

    T[0, 0] = c
    T[0, 2] = s
    T[2, 0] = -s
    T[2, 2] = c

    return T


def rpy_to_rotation(roll, pitch, yaw):
    Rx = rotation_x_homogeneous(roll)[:3, :3]
    Ry = rotation_y_homogeneous(pitch)[:3, :3]
    Rz = rotation_z_homogeneous(yaw)[:3, :3]

    # URDF convention: fixed-axis roll, pitch, yaw
    # Equivalent rotation matrix: Rz(yaw) * Ry(pitch) * Rx(roll)
    return np.dot(np.dot(Rz, Ry), Rx)


def transform_from_xyz_rpy(xyz, rpy):
    T = np.eye(4)

    roll = rpy[0]
    pitch = rpy[1]
    yaw = rpy[2]

    T[:3, :3] = rpy_to_rotation(roll, pitch, yaw)
    T[:3, 3] = np.asarray(xyz, dtype=float)

    return T


def axis_angle_homogeneous(axis, angle):
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)

    if norm < 1e-12:
        return np.eye(4)

    axis = axis / norm

    x = axis[0]
    y = axis[1]
    z = axis[2]

    c = np.cos(angle)
    s = np.sin(angle)
    C = 1.0 - c

    R = np.array([
        [c + x*x*C,     x*y*C - z*s,   x*z*C + y*s],
        [y*x*C + z*s,   c + y*y*C,     y*z*C - x*s],
        [z*x*C - y*s,   z*y*C + x*s,   c + z*z*C],
    ])

    T = np.eye(4)
    T[:3, :3] = R

    return T