"""
Mathematical helper functions used throughout the Robot Imitation Framework.
"""

from __future__ import annotations

import numpy as np


# ==========================================================
# Basic Vector Operations
# ==========================================================

def magnitude(vector):
    """Return the Euclidean magnitude of a vector."""

    return np.linalg.norm(vector)


def normalise(vector):
    """
    Return a unit vector.

    Raises
    ------
    ValueError
        If the vector magnitude is too small.
    """

    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        raise ValueError("Cannot normalise a zero-length vector.")

    return vector / norm


def distance(point_a, point_b):
    """Euclidean distance between two 3D points."""

    return np.linalg.norm(
        np.asarray(point_a) -
        np.asarray(point_b)
    )


# ==========================================================
# Angle Calculations
# ==========================================================

def angle_between(v1, v2):
    """
    Compute the angle between two vectors.

    Returns
    -------
    float
        Angle in radians.
    """

    v1 = normalise(v1)
    v2 = normalise(v2)

    cosine = np.clip(
        np.dot(v1, v2),
        -1.0,
        1.0
    )

    return np.arccos(cosine)


# ==========================================================
# Coordinate Utilities
# ==========================================================

def midpoint(point_a, point_b):
    """Return the midpoint of two 3D points."""

    return (
        np.asarray(point_a) +
        np.asarray(point_b)
    ) / 2.0


# ==========================================================
# Numerical Derivatives
# ==========================================================

def velocity(
    current_position,
    previous_position,
    dt,
):
    """
    First-order derivative.

    Returns velocity vector.
    """

    if dt <= 0:
        return np.zeros(3)

    return (
        np.asarray(current_position) -
        np.asarray(previous_position)
    ) / dt


def acceleration(
    current_velocity,
    previous_velocity,
    dt,
):
    """
    Second-order derivative.

    Returns acceleration vector.
    """

    if dt <= 0:
        return np.zeros(3)

    return (
        np.asarray(current_velocity) -
        np.asarray(previous_velocity)
    ) / dt


def jerk(
    current_acceleration,
    previous_acceleration,
    dt,
):
    """
    Third-order derivative.

    Returns jerk vector.
    """

    if dt <= 0:
        return np.zeros(3)

    return (
        np.asarray(current_acceleration) -
        np.asarray(previous_acceleration)
    ) / dt


# ==========================================================
# Error Metrics
# ==========================================================

def rmse(target, prediction):
    """
    Root Mean Squared Error.
    """

    target = np.asarray(target)
    prediction = np.asarray(prediction)

    return np.sqrt(
        np.mean(
            (target - prediction) ** 2
        )
    )


def mae(target, prediction):
    """
    Mean Absolute Error.
    """

    target = np.asarray(target)
    prediction = np.asarray(prediction)

    return np.mean(
        np.abs(target - prediction)
    )


# ==========================================================
# Rotation Utilities
# ==========================================================

def rotation_matrix(
    x_axis,
    y_axis,
    z_axis,
):
    """
    Construct a rotation matrix from
    three orthonormal axes.
    """

    return np.column_stack(
        (
            x_axis,
            y_axis,
            z_axis,
        )
    )