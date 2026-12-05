from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]

_EPSILON = 1.0e-12


# =====================================================================
# Result structure
# =====================================================================

@dataclass(frozen=True)
class SkeletonDistanceResult:
    """
    Detailed bidirectional skeleton-distance result.
    """

    normalized_error: float
    total_distance: float
    normalization: float
    source_to_target: FloatArray
    target_to_source: FloatArray


# =====================================================================
# Validation
# =====================================================================

def as_polyline(points: Iterable[ArrayLike], name: str = "polyline", minimum_points: int = 2) -> FloatArray:
    """
    Convert an ordered set of 3D points into shape (N, 3).
    """

    array = np.asarray(points, dtype=np.float64)

    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), received {array.shape}.")

    if array.shape[0] < minimum_points:
        raise ValueError(f"{name} must contain at least {minimum_points} points.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    return array


def as_point(point: ArrayLike, name: str = "point") -> FloatArray:
    """
    Convert one point into shape (3,).
    """

    array = np.asarray(point, dtype=np.float64)

    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), received {array.shape}.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    return array


# =====================================================================
# Point-to-segment
# =====================================================================

def point_to_segment_distance(
    point: ArrayLike,
    segment_start: ArrayLike,
    segment_end: ArrayLike,
    epsilon: float = _EPSILON,
) -> float:
    """
    Calculate shortest Euclidean distance from one point to one segment.
    """

    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")

    p = as_point(point, "point")
    a = as_point(segment_start, "segment_start")
    b = as_point(segment_end, "segment_end")

    segment = b - a
    squared_length = float(np.dot(segment, segment))

    if squared_length <= epsilon:
        return float(np.linalg.norm(p - a))

    projection = float(np.dot(p - a, segment) / squared_length)
    projection = float(np.clip(projection, 0.0, 1.0))

    closest = a + projection * segment

    return float(np.linalg.norm(p - closest))


# =====================================================================
# Vectorised point-to-polyline
# =====================================================================

def points_to_polyline_distances(points: ArrayLike, polyline: ArrayLike, epsilon: float = _EPSILON) -> FloatArray:
    """
    Calculate shortest distance from every query point to a polyline.

    Args:
        points:
            Query points with shape (M, 3).

        polyline:
            Target chain with shape (N, 3).

    Returns:
        Shape (M,) containing the minimum distance from each query point
        to any segment in the polyline.
    """

    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")

    query_points = as_polyline(points, "points", minimum_points=1)
    chain = as_polyline(polyline, "polyline", minimum_points=2)

    segment_start = chain[:-1]
    segment_end = chain[1:]
    segment_vectors = segment_end - segment_start

    squared_lengths = np.sum(segment_vectors * segment_vectors, axis=1)

    point_offsets = query_points[:, None, :] - segment_start[None, :, :]

    projections = np.sum(
        point_offsets * segment_vectors[None, :, :],
        axis=2,
    )

    safe_squared_lengths = np.maximum(squared_lengths, epsilon)

    projections = projections / safe_squared_lengths[None, :]
    projections = np.clip(projections, 0.0, 1.0)

    closest_points = (
        segment_start[None, :, :]
        + projections[:, :, None] * segment_vectors[None, :, :]
    )

    differences = query_points[:, None, :] - closest_points

    squared_distances = np.sum(differences * differences, axis=2)

    degenerate = squared_lengths <= epsilon

    if np.any(degenerate):
        degenerate_distances = query_points[:, None, :] - segment_start[None, degenerate, :]
        squared_distances[:, degenerate] = np.sum(
            degenerate_distances * degenerate_distances,
            axis=2,
        )

    return np.sqrt(np.min(squared_distances, axis=1))


def point_to_polyline_distance(point: ArrayLike, polyline: ArrayLike) -> float:
    """
    Calculate shortest distance from one point to a polyline.
    """

    p = as_point(point, "point")

    return float(
        points_to_polyline_distances(
            p.reshape(1, 3),
            polyline,
        )[0]
    )


def polyline_to_polyline_point_distances(source: ArrayLike, target: ArrayLike) -> FloatArray:
    """
    Calculate source-point distances to the closest target segments.
    """

    source_chain = as_polyline(source, "source")
    target_chain = as_polyline(target, "target")

    return points_to_polyline_distances(
        source_chain,
        target_chain,
    )


# =====================================================================
# Length normalisation
# =====================================================================

def segment_lengths(polyline: ArrayLike) -> FloatArray:
    """
    Return Euclidean length of every polyline segment.
    """

    chain = as_polyline(polyline, "polyline")

    return np.linalg.norm(
        np.diff(chain, axis=0),
        axis=1,
    )


def cumulative_length_normalization(polyline: ArrayLike) -> float:
    """
    Calculate cumulative segment-length normalization.

    For segment lengths:

        L1, L2, ..., Lk

    returns:

        k*L1 + (k-1)*L2 + ... + 1*Lk
    """

    lengths = segment_lengths(polyline)

    weights = np.arange(
        lengths.shape[0],
        0,
        -1,
        dtype=np.float64,
    )

    return float(np.dot(weights, lengths))


def skeleton_error_normalization(
    source: ArrayLike,
    target: ArrayLike,
    epsilon: float = _EPSILON,
) -> float:
    """
    Shared source-target normalization factor.
    """

    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")

    source_chain = as_polyline(source, "source")
    target_chain = as_polyline(target, "target")

    normalization = (
        cumulative_length_normalization(source_chain)
        + cumulative_length_normalization(target_chain)
    )

    return float(max(normalization, epsilon))


# =====================================================================
# Bidirectional skeleton distance
# =====================================================================

def bidirectional_skeleton_error(
    source: ArrayLike,
    target: ArrayLike,
    epsilon: float = _EPSILON,
) -> SkeletonDistanceResult:
    """
    Calculate normalized bidirectional point-to-polyline skeleton error.

    For every source point:

        source point -> closest target segment

    and every target point:

        target point -> closest source segment

    The two distance sums are added and normalized by the cumulative
    chain-length factor.
    """

    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")

    source_chain = as_polyline(source, "source")
    target_chain = as_polyline(target, "target")

    source_to_target = points_to_polyline_distances(
        source_chain,
        target_chain,
        epsilon=epsilon,
    )

    target_to_source = points_to_polyline_distances(
        target_chain,
        source_chain,
        epsilon=epsilon,
    )

    total_distance = float(
        np.sum(source_to_target)
        + np.sum(target_to_source)
    )

    normalization = skeleton_error_normalization(
        source_chain,
        target_chain,
        epsilon=epsilon,
    )

    normalized_error = total_distance / normalization

    return SkeletonDistanceResult(
        normalized_error=float(normalized_error),
        total_distance=total_distance,
        normalization=normalization,
        source_to_target=source_to_target.copy(),
        target_to_source=target_to_source.copy(),
    )


def squared_skeleton_cost(source: ArrayLike, target: ArrayLike) -> float:
    """
    Return squared normalized skeleton error.
    """

    result = bidirectional_skeleton_error(source, target)

    return float(result.normalized_error ** 2)