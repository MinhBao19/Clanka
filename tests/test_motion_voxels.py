import numpy as np
import pytest

from motion.voxels import voxel_mesh


@pytest.mark.parametrize(("tag", "height"), [
    ("glass", 0.10),
    ("coffee_coaster", 0.024),
    ("bottle", 0.18),
    ("can", 0.12),
    ("trash", 0.05),
    ("trash_bin", 0.20),
])
def test_fixture_meshes_are_centered_in_metres(tag, height):
    vertices, triangles, colors = voxel_mesh(tag)
    assert vertices.shape[1] == triangles.shape[1] == colors.shape[1] == 3
    assert len(vertices) == len(colors)
    assert triangles.max() < len(vertices)
    np.testing.assert_allclose(vertices.min(axis=0), -vertices.max(axis=0), atol=1e-6)
    assert np.ptp(vertices[:, 2]) == pytest.approx(height)
    assert len(np.unique(colors, axis=0)) >= 2


@pytest.mark.parametrize("tag", ["glass", "trash_bin"])
def test_container_top_has_no_face_at_the_object_origin(tag):
    vertices, triangles, _ = voxel_mesh(tag)
    faces = vertices[triangles]
    top_faces = faces[np.all(np.isclose(faces[:, :, 2], vertices[:, 2].max()), axis=1)]
    assert len(top_faces) > 0
    xy = top_faces[:, :, :2]
    crosses_origin = np.all((xy.min(axis=1) <= 0) & (xy.max(axis=1) >= 0), axis=1)
    assert not np.any(crosses_origin)


def test_unknown_labels_get_an_outward_facing_voxel_cube():
    vertices, triangles, colors = voxel_mesh("unclassified sample")
    faces = vertices[triangles]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    assert np.all(np.sum(normals * faces.mean(axis=1), axis=1) > 0)
    assert len(np.unique(colors, axis=0)) == 1
