"""Physical placement in the virtual tabletop's modeled prop geometry."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

from .voxels import _shape, object_size_m, voxel_mesh


_BINS = {"bin", "trash_bin", "trash_can", "waste_bin", "garbage_bin", "garbage_can", "rubbish_bin", "wastebasket"}
_CUPS = {"cup", "glass", "mug"}
_TOLERANCE = 0.001
_GAP = 0.004


def _name(obj):
    return obj.get("display_label") or obj["object_id"]


@lru_cache(maxsize=128)
def _mesh(tag, size):
    return np.unique(voxel_mesh(tag, size)[0], axis=0)


def _vertices(obj):
    return _mesh(obj["tag"], tuple(object_size_m(obj)[0]))


def _aperture(obj):
    """Return the usable opening, floor, rim, and optional circular bore."""
    tag = "_".join(obj["tag"].lower().replace("-", " ").split())
    cup = tag.rsplit("_", 1)[-1] in _CUPS
    if tag not in _BINS and not cup:
        return None
    size = np.asarray(object_size_m(obj)[0])
    voxels, _ = _shape(tag)
    cells = np.asarray(list(voxels))
    cell_size = size / (np.ptp(cells, axis=0) + 1)
    floor_layers = 2 if cup else 1
    floor = cell_size[2] * floor_layers - size[2] / 2
    if cup:
        walls = cells[cells[:, 2] >= floor_layers, :2]
        inward_edges = np.maximum(np.abs(walls) - 0.5, 0) * cell_size[:2]
        radius = float(np.min(np.linalg.norm(inward_edges, axis=1)))
        half = np.full(2, radius)
    else:
        radius = None
        half = size[:2] / 2 - cell_size[:2]
    return -half, half, floor, size[2] / 2, radius


def _overlaps(low, high, other_low, other_high):
    return bool(np.all(np.minimum(high, other_high) - np.maximum(low, other_low) > _TOLERANCE))


class _Placement:
    def __init__(self, objects, object_id, target_id, relation, rotation, base_from_frame):
        source, target = objects[object_id], objects[target_id]
        self.label = f"{_name(source)} {'inside' if relation == 'inside' else 'on'} {_name(target)}"
        self.target_pose = np.asarray(target["transform"])
        upright = self.target_pose[:3, 2]
        if base_from_frame is not None:
            upright = np.asarray(base_from_frame)[:3, :3] @ upright
        if not np.allclose(upright, [0, 0, 1], atol=_TOLERANCE, rtol=0):
            raise ValueError(f"Cannot place {self.label} while the destination is tilted.")
        self.rotation = rotation
        self.vertices = _vertices(source) @ rotation.T
        self.low = self.vertices.min(axis=0)
        self.high = self.vertices.max(axis=0)
        self.radius = self.surface = None
        aperture = _aperture(target)
        if relation == "inside":
            if aperture is None:
                raise ValueError(f"Cannot place {self.label}. The destination has no modeled opening.")
            lower, upper, floor, rim, self.radius = aperture
            if self.high[2] - self.low[2] > rim - floor + _TOLERANCE:
                raise ValueError(f"Cannot place {self.label}. The item is taller than the usable container depth.")
            self.height = floor - self.low[2]
            self.arrival_height = max(rim - self.low[2] + _GAP, target.get("drop_offset_m", (0, 0, 0))[2])
            self.footprint = np.unique(self.vertices[:, :2], axis=0)
            self.preferred = np.asarray(target.get("inside_offset_m", (0, 0, 0))[:2])
            self.pack = not np.any(self.preferred)
        elif relation == "on":
            if aperture is not None:
                raise ValueError(f"Cannot place {self.label}. The open rim has no solid support surface.")
            support = _vertices(target)
            top = support[:, 2].max()
            support = np.unique(support[support[:, 2] >= top - _TOLERANCE, :2], axis=0)
            self.surface = ConvexHull(support).equations
            lower, upper = support.min(axis=0), support.max(axis=0)
            self.height = self.arrival_height = top - self.low[2]
            self.footprint = np.unique(self.vertices[self.vertices[:, 2] <= self.low[2] + _TOLERANCE, :2], axis=0)
            self.preferred = np.asarray(target.get("placement_offset_m", (0, 0, 0))[:2])
            self.pack = False
        else:
            raise ValueError("Choose an inside or on placement.")

        self.minimum = lower - self.footprint.min(axis=0)
        self.maximum = upper - self.footprint.max(axis=0)
        if np.any(self.minimum > self.maximum + _TOLERANCE):
            raise ValueError(f"Cannot place {self.label}. The item does not fit the opening or support.")

        self.occupied = []
        for other_id, other in objects.items():
            if other_id in (object_id, target_id):
                continue
            relative = np.linalg.solve(self.target_pose, other["transform"])
            points = _vertices(other) @ relative[:3, :3].T + relative[:3, 3]
            self.occupied.append((points.min(axis=0), points.max(axis=0)))

    def fits(self, xy):
        if np.any(xy < self.minimum - _TOLERANCE) or np.any(xy > self.maximum + _TOLERANCE):
            return False
        footprint = self.footprint + xy
        if self.radius is not None and np.any(np.linalg.norm(footprint, axis=1) > self.radius + _TOLERANCE):
            return False
        return self.surface is None or bool(np.all(footprint @ self.surface[:, :2].T
                                                   + self.surface[:, 2] <= _TOLERANCE))

    def clear(self, position):
        low, high = self.low + position, self.high + position
        return not any(_overlaps(low, high, other_low, other_high) for other_low, other_high in self.occupied)

    def slot(self):
        preferred = self.minimum + _GAP if self.pack else self.preferred
        anchor = np.clip(preferred, self.minimum, self.maximum)
        axes = []
        for axis, (low, high) in enumerate(zip(self.minimum, self.maximum)):
            positions = [anchor[axis], (low + high) / 2, low, high, low + _GAP, high - _GAP]
            for occupied_low, occupied_high in self.occupied:
                positions.extend((occupied_low[axis] - self.high[axis] - _GAP,
                                  occupied_high[axis] - self.low[axis] + _GAP))
            axes.append(np.unique(np.clip(positions, low, high)))
        candidates = sorted(product(*axes), key=lambda xy: np.linalg.norm(np.asarray(xy) - anchor))
        for xy in candidates:
            if self.fits(xy) and self.clear(np.array([*xy, self.height])):
                return xy
        raise ValueError(f"Cannot place {self.label}. No clear slot fits the item.")

    def pose(self, xy, height):
        pose = np.eye(4)
        pose[:3, :3] = self.rotation
        pose[:3, 3] = [*xy, height]
        return (self.target_pose @ pose).tolist()


def placement_transforms(objects, object_id, target_id, relation, *, base_from_frame=None):
    """Return scene-frame arrival and settled poses for a new tabletop placement."""
    placement = _Placement(objects, object_id, target_id, relation, np.eye(3), base_from_frame)
    xy = placement.slot()
    return placement.pose(xy, placement.arrival_height), placement.pose(xy, placement.height)


def validate_placement(objects, object_id, target_id, relation, *, base_from_frame=None):
    """Raise ValueError when a saved on/inside relation lacks fit, support, or clearance."""
    child, target = objects[object_id], objects[target_id]
    pose = np.linalg.solve(target["transform"], child["transform"])
    placement = _Placement(objects, object_id, target_id, relation, pose[:3, :3], base_from_frame)
    position = pose[:3, 3]
    if abs(position[2] - placement.height) > _TOLERANCE or not placement.fits(position[:2]):
        raise ValueError(f"The saved position for {placement.label} does not fit or rest on its support.")
    if not placement.clear(position):
        raise ValueError(f"The saved position for {placement.label} overlaps another item.")
