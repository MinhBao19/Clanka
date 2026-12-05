"""
Geometry utilities for coordinate transformations and trajectories.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from shared.math_utils import normalise


def transform_point(
    point: Iterable[float],
    rotation: np.ndarray,
    translation: Iterable[float],
) -> np.ndarray:
    """
    Transform a 3D point using a rotation and translation.

    Parameters
    ----------
    point
        Three-dimensional input point.
    rotation
        3x3 rotation matrix.
    translation
        Three-dimensional translation vector.
    """

    point_array = np.asarray(
        point,
        dtype=np.float64,
    )

    translation_array = np.asarray(
        translation,
        dtype=np.float64,
    )

    rotation_array = np.asarray(
        rotation,
        dtype=np.float64,
    )

    if point_array.shape != (3,):
        raise ValueError(
            "Point must have shape (3,)."
        )

    if translation_array.shape != (3,):
        raise ValueError(
            "Translation must have shape (3,)."
        )

    if rotation_array.shape != (3, 3):
        raise ValueError(
            "Rotation matrix must have shape (3, 3)."
        )

    return (
        rotation_array @ point_array
        + translation_array
    )


def inverse_transform_point(
    point: Iterable[float],
    rotation: np.ndarray,
    translation: Iterable[float],
) -> np.ndarray:
    """
    Transform a point from a parent frame back into a local frame.
    """

    point_array = np.asarray(
        point,
        dtype=np.float64,
    )

    translation_array = np.asarray(
        translation,
        dtype=np.float64,
    )

    rotation_array = np.asarray(
        rotation,
        dtype=np.float64,
    )

    return rotation_array.T @ (
        point_array - translation_array
    )


def homogeneous_transform(
    rotation: np.ndarray,
    translation: Iterable[float],
) -> np.ndarray:
    """
    Construct a 4x4 homogeneous transformation matrix.
    """

    rotation_array = np.asarray(
        rotation,
        dtype=np.float64,
    )

    translation_array = np.asarray(
        translation,
        dtype=np.float64,
    )

    if rotation_array.shape != (3, 3):
        raise ValueError(
            "Rotation matrix must have shape (3, 3)."
        )

    if translation_array.shape != (3,):
        raise ValueError(
            "Translation must have shape (3,)."
        )

    transform = np.eye(
        4,
        dtype=np.float64,
    )

    transform[:3, :3] = rotation_array
    transform[:3, 3] = translation_array

    return transform


def apply_homogeneous_transform(
    point: Iterable[float],
    transform: np.ndarray,
) -> np.ndarray:
    """
    Apply a 4x4 homogeneous transformation to a 3D point.
    """

    point_array = np.asarray(
        point,
        dtype=np.float64,
    )

    transform_array = np.asarray(
        transform,
        dtype=np.float64,
    )

    if point_array.shape != (3,):
        raise ValueError(
            "Point must have shape (3,)."
        )

    if transform_array.shape != (4, 4):
        raise ValueError(
            "Transform must have shape (4, 4)."
        )

    homogeneous_point = np.append(
        point_array,
        1.0,
    )

    transformed = (
        transform_array @ homogeneous_point
    )

    return transformed[:3]


def invert_homogeneous_transform(
    transform: np.ndarray,
) -> np.ndarray:
    """
    Invert a rigid 4x4 homogeneous transformation.
    """

    transform_array = np.asarray(
        transform,
        dtype=np.float64,
    )

    if transform_array.shape != (4, 4):
        raise ValueError(
            "Transform must have shape (4, 4)."
        )

    rotation = transform_array[:3, :3]
    translation = transform_array[:3, 3]

    inverse = np.eye(
        4,
        dtype=np.float64,
    )

    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation

    return inverse


def frame_from_axes(
    forward_axis: Iterable[float],
    left_axis: Iterable[float],
    up_axis: Iterable[float],
) -> np.ndarray:
    """
    Construct a rotation matrix from three coordinate-frame axes.

    Axis convention:
        x: forward
        y: left
        z: up
    """

    forward = normalise(
        np.asarray(
            forward_axis,
            dtype=np.float64,
        )
    )

    left = normalise(
        np.asarray(
            left_axis,
            dtype=np.float64,
        )
    )

    up = normalise(
        np.asarray(
            up_axis,
            dtype=np.float64,
        )
    )

    return np.column_stack(
        (
            forward,
            left,
            up,
        )
    )


def interpolate_line(
    start: Iterable[float],
    end: Iterable[float],
    number_of_points: int,
) -> np.ndarray:
    """
    Generate evenly spaced points along a straight line.
    """

    if number_of_points < 2:
        raise ValueError(
            "number_of_points must be at least 2."
        )

    start_array = np.asarray(
        start,
        dtype=np.float64,
    )

    end_array = np.asarray(
        end,
        dtype=np.float64,
    )

    if start_array.shape != (3,):
        raise ValueError(
            "Start point must have shape (3,)."
        )

    if end_array.shape != (3,):
        raise ValueError(
            "End point must have shape (3,)."
        )

    return np.linspace(
        start_array,
        end_array,
        number_of_points,
    )


def path_length(
    points: np.ndarray,
) -> float:
    """
    Calculate the total Euclidean length of a path.
    """

    point_array = np.asarray(
        points,
        dtype=np.float64,
    )

    if point_array.ndim != 2:
        raise ValueError(
            "Points must be a two-dimensional array."
        )

    if point_array.shape[1] != 3:
        raise ValueError(
            "Each point must contain three coordinates."
        )

    if len(point_array) < 2:
        return 0.0

    differences = np.diff(
        point_array,
        axis=0,
    )

    segment_lengths = np.linalg.norm(
        differences,
        axis=1,
    )

    return float(
        np.sum(segment_lengths)
    )