"""Small display meshes in each object's local, Z-up coordinates."""

from itertools import product

import numpy as np


# Corners are wound outwards. Only faces without a neighboring voxel are emitted.
_FACES = (
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
)


def _round(layers):
    """Build circular layers from outer radius, inner radius, and RGB."""
    voxels = {}
    for z, (outer, inner, color) in enumerate(layers):
        edge = int(outer)
        for x, y in product(range(-edge, edge + 1), repeat=2):
            if inner ** 2 <= x * x + y * y <= outer ** 2:
                voxels[x, y, z] = color
    return voxels


def _bin_grid():
    return {
        (x, y, z): (87, 176, 149) if z == 11 else (47, 112, 93)
        for x, y, z in product(range(-6, 7), range(-5, 6), range(12))
        if z == 0 or abs(x) == 6 or abs(y) == 5
    }


def _shape(tag: str):
    kind = "_".join(tag.lower().replace("-", " ").split())
    family = kind.rsplit("_", 1)[-1]
    if kind in {"bin", "trash_bin", "trash_can", "waste_bin", "garbage_bin", "garbage_can",
                "rubbish_bin", "wastebasket"}:
        return _bin_grid(), (0.019, 0.019, 0.2 / 12)
    if family == "bottle":
        teal, label, cap = (33, 153, 143), (117, 211, 182), (231, 225, 183)
        layers = ([(3.5, 0, teal)] * 3 + [(3.5, 0, label)] * 5 + [(3.5, 0, teal)] * 3
                  + [(3, 0, teal), (2.5, 0, teal), (2, 0, teal)]
                  + [(1.6, 0, teal)] * 2 + [(1.7, 0, cap)] * 2)
        return _round(layers), (0.010, 0.010, 0.010)
    if family == "can":
        rim, red, label = (173, 182, 185), (193, 53, 49), (228, 183, 74)
        layers = [(3.1, 0, rim)] + [(3.5, 0, red)] * 4 + [(3.5, 0, label)] * 2 + [(3.5, 0, red)] * 4
        return _round(layers + [(3.1, 0, rim)]), (0.009, 0.009, 0.010)
    if family in {"glass", "cup", "mug"}:
        blue, rim = (70, 145, 191), (157, 213, 231)
        layers = [(2.5, 0, blue)] * 2 + [(3, 1.8, blue)] * 3
        layers += [(3.5, 2.4, blue)] * 4 + [(3.5, 2.4, rim)]
        return _round(layers), (0.011, 0.011, 0.010)
    if family == "coaster":
        layers = [(4.3, 0, (137, 82, 47)), (4.3, 0, (181, 124, 71))]
        return _round(layers), (0.012, 0.012, 0.012)
    if family in {"trash", "rubbish", "garbage", "waste", "wrapper", "paper"}:
        beige, cream = (174, 152, 112), (219, 207, 174)
        layers = [(1.5, 0, beige), (2.5, 0, cream), (2.9, 0, beige),
                  (2.2, 0, cream), (1.5, 0, cream)]
        voxels = _round(layers)
        del voxels[2, 2, 2], voxels[-2, -1, 1], voxels[1, -1, 4]
        return voxels, (0.012, 0.012, 0.010)

    voxels = dict.fromkeys(product(range(-1, 2), range(-1, 2), range(3)), (125, 144, 181))
    return voxels, (0.018, 0.018, 0.018)


def object_size_m(obj: dict) -> tuple[list[float], str]:
    """Get metric XYZ extents from the scene or the occupied voxel bounds."""
    size = obj.get("size_m")
    if size is not None:
        if (not isinstance(size, (list, tuple)) or len(size) != 3
                or any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
                       for value in size)):
            raise ValueError(f"{obj['object_id']}: size_m must be three positive finite extents")
        source = obj.get("size_source") or "provided"
        if not isinstance(source, str):
            raise ValueError(f"{obj['object_id']}: size_source must be a string")
        return list(map(float, size)), source

    voxels, cell = _shape(obj["tag"])
    bounds = np.ptp(np.asarray(list(voxels)), axis=0) + 1
    return [float(round(value, 9)) for value in bounds * cell], "mesh_bounds"


def voxel_mesh(tag: str, size_m=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local XYZ vertices in metres, triangle indices, and vertex RGB.

    The grid is centred on the detected object origin. A scene transform is
    intentionally not part of this function.
    """
    voxels, cell = _shape(tag)
    height = 1 + max(z for _, _, z in voxels)
    vertices, triangles, colors = [], [], []
    for (x, y, z), color in voxels.items():
        for (dx, dy, dz), corners in _FACES:
            if (x + dx, y + dy, z + dz) in voxels:
                continue
            start = len(vertices)
            vertices.extend(
                ((x + u - 0.5) * cell[0],
                 (y + v - 0.5) * cell[1],
                 (z + w - height / 2) * cell[2])
                for u, v, w in corners
            )
            triangles.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))
            colors.extend((color,) * 4)

    positions = np.asarray(vertices, dtype=np.float32)
    if size_m is not None:
        positions *= np.asarray(size_m) / np.ptp(positions, axis=0)
    return (
        positions,
        np.asarray(triangles, dtype=np.uint32),
        np.asarray(colors, dtype=np.uint8),
    )
