"""Geometry for the tabletop in Baxter's base frame, in metres."""

from random import Random

import numpy as np

from .voxels import voxel_mesh


X_LIMITS = (0.18, 0.92)
Y_LIMITS = (-0.36, 0.36)
TOP_Z = 0.0
TABLE_THICKNESS = 0.04
TABLE_HEIGHT = 0.76
LEG_WIDTH = 0.045
OBJECT_GAP = 0.02

# Prefer the central reach shared by both arms. Use the rest of the table
# when a larger or crowded scene needs the space.
_REACH = ((0.37, 0.67), (-0.19, 0.19))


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
    vertices, _, _ = voxel_mesh(obj["tag"], obj["size_m"])
    offsets = vertices @ pose[:3, :3].T
    low = offsets.min(axis=0)
    high = offsets.max(axis=0)
    for axis, (start, end) in enumerate((X_LIMITS, Y_LIMITS)):
        position = pose[axis, 3]
        if position + low[axis] < start or position + high[axis] > end:
            raise ValueError(f"{obj['object_id']} extends past the edge of the table.")
    pose[2, 3] = TOP_Z - low[2]
    return np.linalg.solve(base_from_frame, pose).tolist()


def shuffled_poses(scene, *, rng=None):
    """Pack current props upright and independently on the table."""
    rng = Random() if rng is None else rng
    objects = sorted(scene["objects"], key=lambda obj: obj["size_m"][0] * obj["size_m"][1], reverse=True)
    if sum(obj["size_m"][0] * obj["size_m"][1] for obj in objects) > (
        (X_LIMITS[1] - X_LIMITS[0]) * (Y_LIMITS[1] - Y_LIMITS[0])
    ):
        raise ValueError("The objects do not fit together on the table.")
    frame_from_base = np.linalg.inv(scene.get("base_from_frame", np.eye(4)))
    for x_range, y_range in (_REACH, (X_LIMITS, Y_LIMITS)):
        for _ in range(8):
            placements = _pack(objects, x_range, y_range, rng)
            if placements is not None:
                poses = {}
                for obj, (x, y, _, _) in zip(objects, placements):
                    pose = np.eye(4)
                    pose[:3, 3] = x, y, TOP_Z + obj["size_m"][2] / 2
                    poses[obj["object_id"]] = (frame_from_base @ pose).tolist()
                return poses
    raise ValueError("Could not fit the objects together on the table.")


def _pack(objects, x_range, y_range, rng):
    occupied = []
    for obj in objects:
        half_x, half_y = (size / 2 for size in obj["size_m"][:2])
        x0 = max(x_range[0], X_LIMITS[0] + half_x)
        x1 = min(x_range[1], X_LIMITS[1] - half_x)
        y0 = max(y_range[0], Y_LIMITS[0] + half_y)
        y1 = min(y_range[1], Y_LIMITS[1] - half_y)
        if x0 > x1 or y0 > y1:
            return None
        for _ in range(160):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if all(abs(x - px) >= half_x + hx + OBJECT_GAP or abs(y - py) >= half_y + hy + OBJECT_GAP
                   for px, py, hx, hy in occupied):
                occupied.append((x, y, half_x, half_y))
                break
        else:
            return None
    return occupied
