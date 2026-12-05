"""Geometry for the tabletop in Baxter's base frame, in metres."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from random import Random

import numpy as np

from .placement import validate_placement
from .voxels import _shape, object_size_m


X_LIMITS = (0.18, 0.92)
Y_LIMITS = (-0.36, 0.36)
TOP_Z = 0.0
TABLE_THICKNESS = 0.04
TABLE_HEIGHT = 0.76
LEG_WIDTH = 0.045
OBJECT_GAP = 0.02

# These are preferred center regions for layout, in decreasing order of reach.
_REGIONS = (((0.37, 0.67), (-0.19, 0.19)), ((0.32, 0.72), (-0.25, 0.25)), (X_LIMITS, Y_LIMITS))
_GEOMETRY_TOL = 1e-8
_CENTER_X = 0.52


@dataclass(frozen=True)
class _Geometry:
    pose: np.ndarray
    centers: np.ndarray
    cell_half_size: np.ndarray
    low: np.ndarray
    high: np.ndarray


@lru_cache(maxsize=128)
def _voxel_boxes(tag, size):
    grid, _ = _shape(tag)
    centers = np.asarray(tuple(grid), dtype=float)
    cell = np.asarray(size) / (np.ptp(centers, axis=0) + 1)
    centers[:, 2] -= centers[:, 2].max() / 2
    return centers * cell, cell / 2


def _geometry(obj, pose):
    size, _ = object_size_m(obj)
    local, cell_half_size = _voxel_boxes(obj["tag"], tuple(size))
    rotation = pose[:3, :3]
    centers = local @ rotation.T + pose[:3, 3]
    half_size = np.abs(rotation) @ cell_half_size
    return _Geometry(pose, centers, cell_half_size, centers.min(axis=0) - half_size, centers.max(axis=0) + half_size)


def _overlap(first, second):
    if np.any(np.minimum(first.high, second.high) - np.maximum(first.low, second.low) <= _GEOMETRY_TOL):
        return False
    # All voxels of one object share its axes. After the outer bounds check,
    # test the occupied cells using the separating axes for two oriented boxes.
    first_axes = first.pose[:3, :3].T
    second_axes = second.pose[:3, :3].T
    axes = np.vstack((first_axes[::-1], second_axes, np.cross(first_axes[:, None], second_axes).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > _GEOMETRY_TOL] / lengths[lengths > _GEOMETRY_TOL, None]
    overlap_width = (np.abs(first_axes @ axes.T).T @ first.cell_half_size
                     + np.abs(second_axes @ axes.T).T @ second.cell_half_size - _GEOMETRY_TOL)
    first_projected, second_projected = first.centers @ axes.T, second.centers @ axes.T
    rows, columns = np.nonzero(np.abs(first_projected[:, 0, None] - second_projected[None, :, 0]) < overlap_width[0])
    for axis, width in enumerate(overlap_width[1:], start=1):
        if not len(rows):
            return False
        keep = np.abs(first_projected[rows, axis] - second_projected[columns, axis]) < width
        rows, columns = rows[keep], columns[keep]
    return bool(len(rows))


def _bounds_error(object_id, geometry):
    for axis, (start, end) in enumerate((X_LIMITS, Y_LIMITS)):
        if geometry.low[axis] < start - _GEOMETRY_TOL or geometry.high[axis] > end + _GEOMETRY_TOL:
            return f"{object_id} extends past the edge of the table."
    if geometry.low[2] < TOP_Z - _GEOMETRY_TOL:
        return f"{object_id} extends below the tabletop."
    return None


def _placement_error(object_id, geometry, others):
    if error := _bounds_error(object_id, geometry):
        return error
    for other_id, other_geometry in others:
        if object_id != other_id and _overlap(geometry, other_geometry):
            return f"{object_id} overlaps {other_id}."
    return None


def table_boxes():
    """Return the centers and full sizes of the slab and its four legs."""
    x0, x1 = X_LIMITS
    y0, y1 = Y_LIMITS
    leg_height = TABLE_HEIGHT - TABLE_THICKNESS
    inset = 1.5 * LEG_WIDTH
    centers = [[(x0 + x1) / 2, (y0 + y1) / 2, TOP_Z - TABLE_THICKNESS / 2]]
    sizes = [[x1 - x0, y1 - y0, TABLE_THICKNESS]]
    for x in (x0 + inset, x1 - inset):
        for y in (y0 + inset, y1 - inset):
            centers.append([x, y, TOP_Z - TABLE_THICKNESS - leg_height / 2])
            sizes.append([LEG_WIDTH, LEG_WIDTH, leg_height])
    return centers, sizes


def place_on_table(scene, obj):
    """Adjust the height of a pose until its lowest voxel touches the table."""
    base_from_frame = np.asarray(scene.get("base_from_frame", np.eye(4)), dtype=float)
    pose = base_from_frame @ obj["transform"]
    geometry = _geometry(obj, pose)
    pose[2, 3] += TOP_Z - geometry.low[2]
    if error := _bounds_error(obj["object_id"], _geometry(obj, pose)):
        raise ValueError(error)
    return np.linalg.solve(base_from_frame, pose).tolist()


def validate_tabletop_placement(scene, obj):
    """Raise if a final virtual pose leaves the tabletop or intersects another prop."""
    base = np.asarray(scene.get("base_from_frame", np.eye(4)), dtype=float)
    object_id = obj["object_id"]
    others = ((other["object_id"], _geometry(other, base @ other["transform"])) for other in scene["objects"]
              if other["object_id"] != object_id)
    if error := _placement_error(object_id, _geometry(obj, base @ obj["transform"]), others):
        raise ValueError(error)


def _upright_pose(x, y, height):
    pose = np.eye(4)
    pose[:3, 3] = x, y, TOP_Z + height / 2
    return pose


def _prop_sizes(objects):
    sizes = [(obj["object_id"], object_size_m(obj)[0]) for obj in objects]
    return sorted(sizes, key=lambda entry: entry[1][0] * entry[1][1], reverse=True)


def _same_side_pair(objects):
    drink = coaster = None
    for obj in objects:
        family = "_".join(obj["tag"].lower().replace("-", " ").split()).rsplit("_", 1)[-1]
        if drink is None and family in {"glass", "cup", "mug"}:
            drink = obj["object_id"]
        if coaster is None and family == "coaster":
            coaster = obj["object_id"]
    return {drink, coaster} if drink and coaster else set()


def _anchored_centers(x0, x1, y0, y1, half_x, half_y, occupied):
    xs = {x0, x1, (x0 + x1) / 2}
    ys = {y0, y1, (y0 + y1) / 2}
    for x, y, width, depth in occupied:
        xs.update((x - width - half_x - OBJECT_GAP, x + width + half_x + OBJECT_GAP))
        ys.update((y - depth - half_y - OBJECT_GAP, y + depth + half_y + OBJECT_GAP))
    return product((x for x in sorted(xs) if x0 <= x <= x1), (y for y in sorted(ys) if y0 <= y <= y1))


def _pack(objects, region, rng, paired, *, occupied=(), constructive=False, preferred_regions=None):
    side = rng.choice((-1, 1))
    occupied = list(occupied)
    result = {}
    for object_id, (width, depth, height) in objects:
        x_range, y_range = preferred_regions.get(object_id, region) if preferred_regions else region
        half_x, half_y = width / 2, depth / 2
        x0, x1 = max(x_range[0], X_LIMITS[0] + half_x), min(x_range[1], X_LIMITS[1] - half_x)
        y0, y1 = max(y_range[0], Y_LIMITS[0] + half_y), min(y_range[1], Y_LIMITS[1] - half_y)
        if object_id in paired:
            if side > 0:
                y0 = max(y0, OBJECT_GAP / 2)
            else:
                y1 = min(y1, -OBJECT_GAP / 2)
        if x0 > x1 or y0 > y1:
            return None
        if constructive:
            centers = list(_anchored_centers(x0, x1, y0, y1, half_x, half_y, occupied))
            if constructive == "edge":
                centers.sort(key=lambda p: (p[1] * side, p[0]))
            else:
                centers.sort(key=lambda p: ((p[0] - _CENTER_X) ** 2 + p[1] ** 2, p[1] * side))
        else:
            centers = ((rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(100))
        for x, y in centers:
            if all(abs(x - px) + _GEOMETRY_TOL >= half_x + hx + OBJECT_GAP
                   or abs(y - py) + _GEOMETRY_TOL >= half_y + hy + OBJECT_GAP for px, py, hx, hy in occupied):
                occupied.append((x, y, half_x, half_y))
                result[object_id] = _upright_pose(x, y, height)
                break
        else:
            return None
    return result


def _layout(sizes, rng, *, paired=(), occupied=()):
    for region in _REGIONS:
        for pair in (paired, ()) if paired else ((),):
            for constructive in (False,) * 12 + ("center", "edge", "edge"):
                poses = _pack(sizes, region, rng, pair, occupied=occupied, constructive=constructive)
                if poses is not None:
                    return poses
    raise ValueError("Could not fit the objects together on the table.")


def shuffled_poses(scene, *, rng=None, reference_scene=None):
    """Randomize the reference layout when available, then fall back to central packing."""
    rng = Random() if rng is None else rng
    sizes = _prop_sizes(scene["objects"])
    if sum(size[0] * size[1] for _, size in sizes) > (
        (X_LIMITS[1] - X_LIMITS[0]) * (Y_LIMITS[1] - Y_LIMITS[0]) + _GEOMETRY_TOL
    ):
        raise ValueError("The objects do not fit together on the table.")
    frame_from_base = np.linalg.inv(scene.get("base_from_frame", np.eye(4)))
    poses = None
    if reference_scene is not None:
        reference_base = np.asarray(reference_scene.get("base_from_frame", np.eye(4)))
        anchors = {(obj["object_id"], obj["tag"]): (reference_base @ obj["transform"])[:2, 3]
                   for obj in reference_scene["objects"]}
        preferred = {}
        for obj in scene["objects"]:
            center = anchors.get((obj["object_id"], obj["tag"]))
            if center is not None:
                # Keep stock pickup and destination poses near their paired demo positions.
                preferred[obj["object_id"]] = tuple((value - 0.035, value + 0.035) for value in center)
        if preferred:
            for _ in range(12):
                poses = _pack(sizes, _REGIONS[0], rng, (), preferred_regions=preferred)
                if poses is not None:
                    break
    if poses is None:
        poses = _layout(sizes, rng, paired=_same_side_pair(scene["objects"]))
    return {object_id: (frame_from_base @ pose).tolist() for object_id, pose in poses.items()}


def _correct_bounds(geometry):
    pose = geometry.pose.copy()
    for axis, (start, end) in enumerate((X_LIMITS, Y_LIMITS)):
        minimum_shift = start - geometry.low[axis]
        maximum_shift = end - geometry.high[axis]
        if minimum_shift > maximum_shift + _GEOMETRY_TOL:
            return None
        pose[axis, 3] += min(maximum_shift, max(0., minimum_shift))
    pose[2, 3] += max(0., TOP_Z - geometry.low[2])
    return pose


def _saved_relation(obj):
    for relation in ("inside", "on"):
        if target := obj.get(f"{relation}_target_id"):
            return relation, target
    return None, None


def _support_depth(object_id, objects):
    seen = {object_id}
    while (parent_id := _saved_relation(objects[object_id])[1]) in objects and parent_id not in seen:
        seen.add(parent_id)
        object_id = parent_id
    return len(seen) - 1


def _valid_relation(objects, object_id, target_id, relation, base):
    if target_id == object_id or target_id not in objects:
        return False
    try:
        validate_placement(objects, object_id, target_id, relation, base_from_frame=base)
    except ValueError:
        return False
    return True


def repair_tabletop_scene(scene):
    """Repair legacy invalid virtual placements without moving valid props."""
    base_from_frame = scene.get("base_from_frame")
    base = np.eye(4) if base_from_frame is None else np.asarray(base_from_frame, dtype=float)
    original = {obj["object_id"]: obj for obj in scene["objects"]}
    geometry_by_id = {object_id: _geometry(obj, base @ obj["transform"]) for object_id, obj in original.items()}
    support_order = sorted(original, key=lambda object_id: _support_depth(object_id, original))
    kept, invalid = [], []
    for object_id in support_order:
        geometry = geometry_by_id[object_id]
        if _placement_error(object_id, geometry, kept):
            invalid.append(object_id)
        else:
            kept.append((object_id, geometry))

    repairs, displaced = {}, []
    for object_id in invalid:
        obj = original[object_id]
        pose = _correct_bounds(geometry_by_id[object_id])
        if pose is not None:
            corrected = _geometry(obj, pose)
            if not _placement_error(object_id, corrected, kept):
                repairs[object_id] = pose
                kept.append((object_id, corrected))
                continue
        displaced.append(obj)

    if displaced:
        sizes = _prop_sizes(displaced)
        max_height = max(size[2] for _, size in sizes)
        occupied = []
        for _, geometry in kept:
            if geometry.low[2] < TOP_Z + max_height - _GEOMETRY_TOL:
                center = (geometry.low + geometry.high) / 2
                half_size = (geometry.high - geometry.low) / 2
                occupied.append((*center[:2], *half_size[:2]))
        repairs.update(_layout(sizes, Random(0), occupied=occupied))

    # A sound saved placement can follow its support if the support had to
    # move. Keep a clear current pose if translating the child would collide.
    repaired_geometry = {**geometry_by_id, **{key: _geometry(original[key], pose) for key, pose in repairs.items()}}
    for object_id in support_order:
        obj = original[object_id]
        relation, target_id = _saved_relation(obj)
        if target_id not in repairs:
            continue
        pair = {object_id: obj, target_id: original[target_id]}
        if not _valid_relation(pair, object_id, target_id, relation, base_from_frame):
            continue
        relative = np.linalg.solve(geometry_by_id[target_id].pose, geometry_by_id[object_id].pose)
        pose = repairs[target_id] @ relative
        geometry = _geometry(obj, pose)
        if not _placement_error(object_id, geometry, repaired_geometry.items()):
            repairs[object_id] = pose
            repaired_geometry[object_id] = geometry

    frame_from_base = np.linalg.inv(base)
    updated = dict(original)
    for object_id, pose in repairs.items():
        updated[object_id] = {**original[object_id], "transform": (frame_from_base @ pose).tolist()}
    changed = bool(repairs)
    for object_id, obj in updated.items():
        relation, target_id = _saved_relation(obj)
        if relation and not _valid_relation(updated, object_id, target_id, relation, base_from_frame):
            updated[object_id] = {**obj, f"{relation}_target_id": None}
            changed = True
    return {**scene, "objects": list(updated.values())} if changed else scene
