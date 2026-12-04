from dataclasses import replace
from pathlib import Path

import mujoco
import pytest

from robotsim.rendering import (
    extract_rendering_metadata,
    resolve_material,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(
    scope="module",
    params=[
        "franka_emika_panda",
        "universal_robots_ur5e",
    ],
)
def metadata(request):

    model = mujoco.MjModel.from_xml_path(
        str(
            ROOT
            / "assets"
            / "robots"
            / request.param
            / "scene.xml"
        )
    )

    return extract_rendering_metadata(
        model,
        request.param,
    )


def test_all_materials_resolve(metadata):

    for geometry in metadata.geometries:

        material = resolve_material(
            geometry,
            metadata,
        )

        assert len(material.rgba) == 4


def test_metallic_range(metadata):

    for geometry in metadata.geometries:

        material = resolve_material(
            geometry,
            metadata,
        )

        assert (
            0.0 <= material.metallic <= 1.0
        )


def test_roughness_range(metadata):

    for geometry in metadata.geometries:

        material = resolve_material(
            geometry,
            metadata,
        )

        assert (
            0.0 <= material.roughness <= 1.0
        )


def test_rgba_range(metadata):

    for geometry in metadata.geometries:

        material = resolve_material(
            geometry,
            metadata,
        )

        assert all(
            0.0 <= value <= 1.0
            for value in material.rgba
        )


def test_geometry_without_material(metadata):

    geometry = replace(

        metadata.geometries[0],

        material_id=None,

        rgba=(0.2, 0.4, 0.6, 1.0),
    )

    material = resolve_material(
        geometry,
        metadata,
    )

    assert material.rgba == geometry.rgba

    assert material.metallic == 0.0


def test_material_colour(metadata):

    geometry = next(
        geometry
        for geometry in metadata.geometries
        if geometry.material_id is not None
    )

    geometry = replace(

        geometry,

        rgba=(0.5, 0.5, 0.5, 1.0),
    )

    material = resolve_material(
        geometry,
        metadata,
    )

    expected = metadata.get_material(
        geometry.material_id
    )

    assert material.rgba == expected.rgba


def test_geometry_colour_override(metadata):

    geometry = replace(

        metadata.geometries[0],

        rgba=(1.0, 0.0, 0.0, 1.0),
    )

    material = resolve_material(
        geometry,
        metadata,
    )

    assert material.rgba == geometry.rgba


def test_transparency(metadata):

    geometry = replace(

        metadata.geometries[0],

        rgba=(1.0, 0.0, 0.0, 0.5),
    )

    material = resolve_material(
        geometry,
        metadata,
    )

    assert material.transparent

    assert material.opacity == 0.5


def test_texture_references(metadata):

    for geometry in metadata.geometries:

        material = resolve_material(
            geometry,
            metadata,
        )

        for texture_id in material.texture_ids:

            if texture_id is not None:

                assert (
                    0
                    <= texture_id
                    < metadata.texture_count
                )
