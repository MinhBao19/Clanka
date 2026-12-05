"""Geometry for the tabletop in Baxter's base frame, in metres."""

from math import ceil, sqrt
from random import Random

import numpy as np

from .voxels import object_size_m


X_LIMITS = (0.18, 0.92)
Y_LIMITS = (-0.36, 0.36)
TOP_Z = 0.0
TABLE_THICKNESS = 0.04
TABLE_HEIGHT = 0.76
LEG_WIDTH = 0.045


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
    """Set a pose's height from the vertical extent of its oriented dimensions."""
    base_from_frame = np.asarray(scene.get("base_from_frame", np.eye(4)), dtype=float)
    pose = base_from_frame @ obj["transform"]
    size, _ = object_size_m(obj)
    pose[2, 3] = TOP_Z + np.abs(pose[2, :3]) @ size / 2
    return np.linalg.solve(base_from_frame, pose).tolist()


def _grid_centers(count, rng, *, with_reference):
    if not count:
        return
    # With a stock layout, use the space between the stock props for extras.
    x0, x1 = (0.40, 0.61) if with_reference else (0.32, 0.72)
    y0, y1 = (-0.09, 0.09) if with_reference else (-0.25, 0.25)
    width, depth = x1 - x0, y1 - y0
    columns = min(count, ceil(sqrt(count * width / depth)))
    rows = ceil(count / columns)
    dx, dy = width / columns, depth / rows
    jitter_x, jitter_y = min(0.015, dx / 5), min(0.015, dy / 5)
    for index in range(count):
        row, column = divmod(index, columns)
        yield (x0 + (column + 0.5) * dx + rng.uniform(-jitter_x, jitter_x),
               y0 + (row + 0.5) * dy + rng.uniform(-jitter_y, jitter_y))


def shuffled_poses(scene, *, rng=None, reference_scene=None):
    """Shuffle upright props, using a common shift around any reference layout."""
    rng = Random() if rng is None else rng
    anchors = {}
    if reference_scene is not None:
        reference_base = np.asarray(reference_scene.get("base_from_frame", np.eye(4)))
        anchors = {(obj["object_id"], obj["tag"]): (reference_base @ obj["transform"])[:2, 3]
                   for obj in reference_scene["objects"]}

    centers, custom = {}, []
    shared_shift = np.array([rng.uniform(-0.018, 0.018), rng.uniform(-0.022, 0.022)])
    for obj in scene["objects"]:
        anchor = anchors.get((obj["object_id"], obj["tag"]))
        if anchor is None:
            custom.append(obj["object_id"])
        else:
            centers[obj["object_id"]] = anchor + shared_shift
    rng.shuffle(custom)
    centers.update(zip(custom, _grid_centers(len(custom), rng, with_reference=bool(centers))))

    frame_from_base = np.linalg.inv(scene.get("base_from_frame", np.eye(4)))
    poses = {}
    for obj in scene["objects"]:
        object_id = obj["object_id"]
        size, _ = object_size_m(obj)
        x, y = centers[object_id]
        pose = np.eye(4)
        pose[:3, 3] = x, y, TOP_Z + size[2] / 2
        poses[object_id] = (frame_from_base @ pose).tolist()
    return poses
