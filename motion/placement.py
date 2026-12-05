"""Nominal virtual prop poses expressed in the destination's local frame."""

from .voxels import object_size_m


def _offset_pose(transform, offset):
    return [[*row[:3], row[3] + sum(axis * distance for axis, distance in zip(row[:3], offset))]
            for row in transform]


def placement_transforms(objects, object_id, target_id, relation):
    """Return the scene-frame arrival and settled poses for a literal placement."""
    source, target = objects[object_id], objects[target_id]
    transform = target["transform"]
    source_height = object_size_m(source)[0][2]
    target_height = object_size_m(target)[0][2]
    if relation == "on":
        x, y, _ = target.get("placement_offset_m", (0, 0, 0))
        pose = _offset_pose(transform, (x, y, (target_height + source_height) / 2))
        return pose, pose
    if relation == "inside":
        x, y, z = target.get("inside_offset_m", (0, 0, 0))
        arrival = _offset_pose(transform, target.get("drop_offset_m", (0, 0, 0.12)))
        settled = _offset_pose(transform, (x, y, z + (source_height - target_height) / 2))
        return arrival, settled
    raise ValueError("Choose an inside or on placement.")
